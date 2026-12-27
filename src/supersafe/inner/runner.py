"""SuperSafe on the SuperMimic humanoid loop: motion tracking with a learned safe set.

The motion-tracking problem is unchanged (same reward, termination, world model and
collection). An obstacle (:mod:`supersafe.obstacles`) adds the constraints
``h_i`` (safe iff ``<= 0``), one per body corridor (``corridors.py``), and optionally one
more for the distance from the episode start (``pos_limit``).

The epigraph form is solved on imagined rollouts of SuperMimic's world model, with
SuperMimic's actor-critic (or BPTT) update:

* Cost ``l = r_max - r`` with ``r`` the tracking reward and ``r_max`` its per-step
  ceiling. A terminated rollout pays ``r_max`` forever, so the cost branch is minus
  SuperMimic's return up to a constant: at a low budget the learner is SuperMimic.
* A termination is an absorbing violation (``h_dead > 0``), so falling is never a
  way to stay safe.
* The actor and the critics ``Vl(x, z)``, ``Vh(x, z)`` see the budget ``z`` through a
  z-encoder; ``z' = (z - l) / gamma`` inside imagination and in the simulator.

At deployment ``z*(x) = min { z : max(max_i Vh_i - level, Vl - z) <= 0 }`` is
re-solved every step (:func:`~supersafe.epigraph.rootfind.solve_epigraph_z_star`), or
read from the distilled student ``z(o, level)``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any
from unittest.mock import patch

import torch
import wandb
from supermimic.replay_buffer import FieldSpec
from supermimic.runners import supermimic_runner
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.tasks.task_spec import resolve_task_specs
from supermimic.utils.maxcoord_helpers import world_frame_bodies
from tensordict import TensorDict

from supersafe.config import EFHumanoidCfg, SuperSafeRunnerCfg
from supersafe.inner.learner import EFHumanoidPolicyLearner
from supersafe.inner.networks import EFHumanoidCritic, EFMultiEncoderAE
from supersafe.inner.representation import pinned_wm_goal
from supersafe.inner.start_point import (
  origin_features,
  sample_origin_bias,
  track_start_frames,
)
from supersafe.inner.world_model_env import EFHumanoidWorldModelEnv
from supersafe.obstacles.corridors import CorridorSpec, corridor_spec


class SuperSafeRunner(SuperMimicRunner):
  """``SuperMimicRunner`` whose policy also learns the safe set of an obstacle.

  Collection feeds the budget to the actor (``z0 ~ U[z_min, z_max]`` at every
  episode start, then the budget dynamics with the simulator's reward). The
  obstacle subclasses (:mod:`supersafe.obstacles`) fill in the scenario hooks.
  """

  def __init__(
    self,
    env: Any,
    cfg: SuperSafeRunnerCfg,
    task_id: str,
    ef: EFHumanoidCfg,
    registry_name: str | None = None,
    device: str = "cuda:0",
    learner_cls: type[EFHumanoidPolicyLearner] = EFHumanoidPolicyLearner,
    solver_name: str = "supermimic",
  ) -> None:
    if ef.obs_frames < 1:
      raise ValueError("obs_frames must be >= 1 (the actor's obstacle view)")
    self.ef = ef
    self._learner_cls = learner_cls
    self._solver_name = solver_name
    self._origin_xy: torch.Tensor | None = (
      None  # origin_obs: observed start point (n, 2)
    )
    super().__init__(env, cfg, task_id, registry_name=registry_name, device=device)
    if ef.global_pos_target == "start":
      track_start_frames(self.motion_cmd)
    if ef.origin_obs:
      self._wrap_origin_hooks()
    n = env.num_envs
    self._budget = self._sample_budget(n)
    if ef.emphasize_share > 0 and ef.emphasize_clips:
      self._emphasize(ef.emphasize_clips.split(","), ef.emphasize_share)

  def _emphasize(self, keys: list[str], share: float) -> None:
    """Mix ``share`` of the reset distribution uniformly over the selected clips'
    bins into whatever the motion command is given (return-based or uniform)."""
    mc = self.motion_cmd
    motion = mc.motion
    names = motion.motion_names
    bins = torch.arange(mc.bin_count, device=motion.motion_ends.device)
    first_frame = (bins * motion.time_step_total + mc.bin_count - 1) // mc.bin_count
    clip = torch.searchsorted(motion.motion_ends, first_frame, right=True)
    clip = clip.clamp(max=len(names) - 1)
    chosen = torch.tensor(
      [any(k in n for k in keys) for n in names], device=clip.device, dtype=torch.float
    )
    target = chosen[clip]
    assert target.sum() > 0, f"no clip matches {keys}"
    target = target / target.sum()
    orig = mc.set_sampling_distribution

    def mixed(probs: torch.Tensor) -> None:
      p = probs.detach().to(target.device, torch.float).clamp_min(0.0)
      p = p / p.sum().clamp_min(1e-12)
      orig((1.0 - share) * p + share * target)

    mc.set_sampling_distribution = mixed
    mixed(torch.ones_like(target))
    picked = [n for n in names if any(k in n for k in keys)]
    print(f"[INFO] Emphasis: {share:.0%} of resets on {len(picked)} clips {picked}")

  def _sample_budget(self, n: int) -> torch.Tensor:
    ef = self.ef
    return ef.z_min + (ef.z_max - ef.z_min) * torch.rand(n, device=self.device)

  # --- origin_obs ----------------------------------------------------------------

  def _fresh_origin(self, aux_state: torch.Tensor) -> torch.Tensor:
    """Observed start points of new episodes: root xy now plus the per-episode offset."""
    return aux_state[:, :2] + sample_origin_bias(
      aux_state.shape[0], self.ef.origin_bias, aux_state.device
    )

  def _wrap_origin_hooks(self) -> None:
    """Add ``origin`` to every actor input built in the simulator (training,
    student distillation, evaluation, ONNX parity all go through
    ``_augment_actor_td``) and re-draw the start point of reset envs after each
    step (``_post_env_step``). Instance attributes, so the scenario overrides of
    both hooks stay as they are."""
    scen_aug, scen_post = self._augment_actor_td, self._post_env_step
    noise = self.ef.origin_noise

    def augment(actor_td: TensorDict, aux_state: torch.Tensor) -> None:
      scen_aug(actor_td, aux_state)
      if self._origin_xy is None:  # first observation after the env's own reset
        self._origin_xy = self._fresh_origin(aux_state)
      actor_td["origin"] = origin_features(
        self._origin_xy, aux_state[..., :3], aux_state[..., 3:7], noise
      )

    def post(next_obs: TensorDict, dones: torch.Tensor) -> None:
      scen_post(next_obs, dones)
      if self._origin_xy is None:
        return
      aux = self._representation.extract_aux_state(
        next_obs["full_state"].to(self.device)
      )
      reset = dones.to(self.device).bool().unsqueeze(-1)
      self._origin_xy = torch.where(reset, self._fresh_origin(aux), self._origin_xy)

    self._augment_actor_td = augment
    self._post_env_step = post

  def _init_policy(self) -> None:
    cfg, ef, wm = self.cfg, self.ef, self._wm
    representation = wm.representation
    actor = EFMultiEncoderAE(
      obs_dim=(  # as SuperMimic's build_actor: sensor frames in proprio mode
        representation.rep_state_dim
        if cfg.actor_obs == "rep_state"
        else representation.proprio_obs_dim(wm.num_actions)
      ),
      action_dim=wm.num_actions,
      task_specs=resolve_task_specs(
        cfg.tasks, representation, wm.num_goals, self.device
      ),
      extra_key=self._actor_extra()[0],
      extra_dim=self._actor_extra()[1],
      origin_dim=2 if ef.origin_obs else 0,
      slot_mix=cfg.slot_mix,
      latent_dim=cfg.latent_dim,
      hidden_dims=cfg.actor_hidden_dims,
      latent_bc_weight=cfg.latent_bc_weight,
      history_length=cfg.history_length,
      nz_enc=ef.nz_enc,
      z_mean=ef.z_mean,
      z_scale=ef.z_scale,
      est_state_dim=representation.rep_state_dim if cfg.estimator else 0,
      est_hidden_dims=cfg.est_hidden_dims,
      est_raw_frames=cfg.est_raw_frames,
    ).to(self.device)
    self._active_task_specs = [
      ts for ts in actor.task_specs if cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]
    _, critic_dim = self._policy_input_dims()
    critic = EFHumanoidCritic(
      critic_dim + self._critic_extra_dim(),
      self._num_constraints() + (1 if ef.pos_limit > 0 else 0),
      ef.critic_hidden_dims,
      ef.nz_enc,
      ef.z_mean,
      ef.z_scale,
    ).to(self.device)
    policy_cfg = cfg.policy
    self.wm_env = self._wm_env_cls(
      **self._wm_env_kwargs(),
      gamma=policy_cfg.gamma,
      z_min=ef.z_min,
      z_max=ef.z_max,
      pin_start=ef.global_pos_target == "start",
      origin_noise=ef.origin_noise if ef.origin_obs else None,
      pos_limit=(ef.pos_limit, ef.pos_h_scale, ef.pos_h_floor)
      if ef.pos_limit > 0
      else None,
      root_pos_std=ef.global_pos_std,
      dynamics=self._dynamics,
      representation=representation,
      env=self.env,
      batch_size=policy_cfg.batch_size,
      replay_buffer=self.replay_buffer,
      task_specs=self._active_task_specs,
      history_length=cfg.history_length,
      termination_softness=cfg.termination_softness,
      device=self.device,
    )
    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)
    self._configure_reset_sampling()
    self.policy_learner = self._learner_cls(
      actor,
      critic,
      self.wm_env,
      policy_cfg,
      ef,
      device=self.device,
      est_weight=cfg.est_weight,
      sim_stats=lambda: self._sim_stats(),
    )

  def run(self) -> None:
    """SuperMimic's training loop without its ONNX export at every checkpoint: that
    exporter knows SuperMimic's actor only (ours: ``scripts/export_onnx.py``)."""
    with patch.object(supermimic_runner, "export_actor_as_onnx", lambda **_: []):
      super().run()

  # --- Scenario hooks (the obstacle subclasses) --------------------------------

  _wm_env_cls: type = EFHumanoidWorldModelEnv

  def _wm_env_kwargs(self) -> dict[str, Any]:
    raise NotImplementedError

  def _num_constraints(self) -> int:
    """Number of obstacle constraints (corridor points)."""
    raise NotImplementedError

  def _actor_extra(self) -> tuple[str, int]:
    """The actor's obstacle observation: key and width."""
    raise NotImplementedError

  def _critic_extra_dim(self) -> int:
    raise NotImplementedError

  def _augment_actor_td(self, actor_td: TensorDict, aux_state: torch.Tensor) -> None:
    """Add the obstacle view to a simulator actor input."""
    raise NotImplementedError

  def _extra_buffer_fields(self) -> dict[str, torch.Tensor]:
    raise NotImplementedError

  def _record_safety(
    self, rep_state: torch.Tensor, curr_states: torch.Tensor, motion_times: torch.Tensor
  ) -> None:
    """Accumulate the simulator's safety statistics of the current (pre-step) state."""
    raise NotImplementedError

  def _sim_stats(self) -> dict[str, torch.Tensor]:
    """The accumulated safety statistics (logged with every policy update)."""
    raise NotImplementedError

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    schema = super()._buffer_schema()
    if self.ef.global_pos_target == "start":
      schema["motion_start"] = FieldSpec(dtype=torch.long)
    if self.ef.origin_obs:
      schema["origin_xy"] = FieldSpec(2)
    return schema

  # --- corridors (obstacle tasks) ---------------------------------------------

  def _corridor_spec(self, core_radius: float, limb_radius: float) -> CorridorSpec:
    if not hasattr(self, "_corridor_spec_t"):
      names = list(self.motion_cmd.cfg.body_names)
      self._corridor_spec_t = corridor_spec(
        self.ef.corridors, names, core_radius, limb_radius, self.device
      )
    return self._corridor_spec_t

  def _body_frames(self, full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World positions (B, N, 3) and rotations (B, N, 3, 3) of the tracked bodies,
    as the world model computes them (so sim and imagination score the same points)."""
    rep = self._representation
    pos, rot, _, _ = world_frame_bodies(
      rep.extract_aux_state(full), rep.represent(full), rep.num_bodies
    )
    return pos, rot

  def _post_env_step(self, next_obs: TensorDict, dones: torch.Tensor) -> None:
    del next_obs, dones

  def critic_obs_sim(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    """The critic input of a simulator state (for z*(x) at deployment)."""
    if self.ef.global_pos_target == "start":
      start = self.motion_cmd._ef_start_frames.to(self.device)
      pin_xy = self.motion.root_pos_w[start][:, :2]
      wm_goal, _ = pinned_wm_goal(self.motion, motion_times, aux_state, pin_xy)
    else:
      wm_goal, _ = self._representation.compute_wm_goal(
        self.motion, motion_times, aux_state
      )
    return torch.cat([rep_state, wm_goal, sim_ctx], dim=-1)

  def _create_log_dir(self, *extra_parts: str):
    """``logs/<task>/<run name>/<timestamp>``: runs started in the same second
    must not share a directory."""
    return super()._create_log_dir(*extra_parts, self.cfg.run_name or "efppo")

  def _init_wandb(self, log_dir, name_suffix: str = "") -> None:
    super()._init_wandb(log_dir, name_suffix)
    wandb.config.update({"efppo": asdict(self.ef)}, allow_val_change=True)
    (log_dir / "efppo.json").write_text(json.dumps(asdict(self.ef), indent=2))
    # Actor-input overrides of the reference runner config, read back by eval.
    runner_over = {
      "inner_solver": self._solver_name,
      "actor_obs": self.cfg.actor_obs,
      "history_length": self.cfg.history_length,
      "estimator": self.cfg.estimator,
      "est_hidden_dims": list(self.cfg.est_hidden_dims),
      "est_raw_frames": self.cfg.est_raw_frames,
    }
    (log_dir / "runner.json").write_text(json.dumps(runner_over, indent=2))

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      curr_goals = obs["goal"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )
      actor_td["budget"] = self._budget.clone()
      self._augment_actor_td(actor_td, aux_state)

      actions = self.policy_learner.actor(actor_td)
      actions = actions + torch.randn_like(actions) * self.policy_learner.cfg.noise

      extra_fields = {"sim_ctx": sim_ctx, **self._extra_buffer_fields()}
      if self.ef.global_pos_target == "start":
        extra_fields["motion_start"] = self.motion_cmd._ef_start_frames.to(
          self.device
        ).clone()
      if self.ef.origin_obs:
        extra_fields["origin_xy"] = self._origin_xy.clone()
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs
      next_obs, rewards, dones, extras = self._step_and_store(
        actions, curr_states, curr_goals, actor_td=actor_td, extra_fields=extra_fields
      )
      self._advance_sim_history(next_obs["actor"].to(self.device), dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

      self._record_safety(rep_state, curr_states, motion_times)
      self._post_env_step(next_obs, dones)

      # Budget dynamics with the simulator's reward; fresh budget on reset.
      cost = self.wm_env.max_step_reward - rewards.to(self.device)
      budget = ((self._budget - cost) / self.policy_learner.cfg.gamma).clamp(
        self.ef.z_min, self.ef.z_max
      )
      reset = dones.to(self.device).bool()
      if self.ef.budget_resample_prob > 0:
        redraw = (
          torch.rand(len(budget), device=self.device) < self.ef.budget_resample_prob
        )
        reset = reset | redraw
      self._budget = torch.where(reset, self._sample_budget(len(budget)), budget)

      if self._sampler is not None:
        manager = self.env.unwrapped.termination_manager
        truncated = manager.time_outs.to(self.device, torch.bool)
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        weights = self._sampler.record(
          motion_times,
          rewards,
          terminated.to(self.device, torch.bool) & ~truncated,
          clip_end,
          truncated & ~clip_end,
        )
        if weights is not None:
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return self.env.num_envs
