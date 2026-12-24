"""The inner problem's learner: the epigraph objective backpropagated through imagination."""

from __future__ import annotations

from collections.abc import Callable

import torch
from supermimic.learners.learner_utils import (
  _optimize_step,
  build_optimizers,
  graph_state,
)
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from tensordict import TensorDict

from supersafe.config import EFHumanoidCfg
from supersafe.epigraph.returns import ef_lambda_returns, ef_objective
from supersafe.inner.networks import EFHumanoidCritic, EFMultiEncoderAE
from supersafe.inner.representation import estimator_weights
from supersafe.inner.world_model_env import EFHumanoidWorldModelEnv


class EFHumanoidPolicyLearner(BpttPolicyLearner):
  """SuperMimic's policy learner with the epigraph objective
  ``max(Gh, Gl - z0)`` and budget-conditioned critics (fit to lambda-returns
  in both modes; bootstrapped into the actor's objective only with
  ``ef.bootstrap``)."""

  def __init__(
    self,
    policy: EFMultiEncoderAE,
    critic: EFHumanoidCritic,
    wm_env: EFHumanoidWorldModelEnv,
    cfg: BpttPolicyLearnerCfg,
    ef: EFHumanoidCfg,
    device: str = "cpu",
    est_weight: float = 1.0,
    sim_stats: Callable[[], dict[str, torch.Tensor]] | None = None,
  ) -> None:
    self.critic = critic
    self.critic_optimizers = build_optimizers([critic], cfg.lr, device=device)
    super().__init__(policy, wm_env, cfg, device)
    self.ef = ef
    self._lam = cfg.lam if isinstance(cfg, ActorCriticPolicyLearnerCfg) else 0.95
    self._vl_dead = wm_env.max_step_reward / (1 - cfg.gamma)
    self._vl_max = 2.0 * self._vl_dead
    self._est_weight = est_weight
    self._train_estimator = policy.estimator is not None
    if self._train_estimator:
      self._est_channel_weights = estimator_weights(wm_env.representation, device)
    self._sim_stats = sim_stats

  def update(self) -> dict[str, torch.Tensor]:
    """SuperMimic's update, with real sensor windows for the estimator added to the
    start states and the simulator's safety statistics to the logs."""
    self.actor.train()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    starts = [self.wm_env.sample_initial_states() for _ in range(self.cfg.num_batches)]
    if self._train_estimator:
      for start in starts:
        start.update(self._sample_est_window())
    logs = self._captured_update(torch.stack(starts))
    return logs if self._sim_stats is None else logs | self._sim_stats()

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    cfg, ef = self.cfg, self.ef
    obs = self.wm_env.reset(start)
    z0 = start["budget"]
    ls, hs, ps, rollout = [], [], [], []
    ret, aux_loss, survival = 0.0, 0.0, 1.0
    aux_fn = getattr(self.actor, "auxiliary_loss", lambda: 0.0)
    est_losses: list[torch.Tensor] = []
    for t in range(cfg.horizon):
      actions = self._rollout_actor(obs)
      if self._train_estimator:  # the estimate against the world model's state
        est_losses.append(
          self._est_loss_of(self.actor._last_estimate, self.wm_env.rep_state)
        )
      next_obs, reward, term_prob, info = self.wm_env.step(actions)
      step = {
        "critic": obs["critic"],
        "budget": obs["budget"],
        "cost": info["cost"],
        "h": info["h"],
        "done": term_prob,
      }
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      ls.append(info["cost"])
      hs.append(info["h"])
      ps.append(term_prob)
      aux_loss = aux_loss + aux_fn()
      ret = ret + cfg.gamma**t * survival * reward.detach()
      survival = survival * (1 - term_prob.detach())
      obs = next_obs

    if ef.bootstrap:
      self.critic.requires_grad_(False)
      vl_last, vh_last = self.critic(obs)
      vl_last = vl_last.clamp(0.0, self._vl_max)
    else:
      vl_last, vh_last = 0.0, None
    gl, gh = ef_objective(
      ls,
      hs,
      cfg.gamma,
      vl_last,
      vh_last,
      ps,
      self._vl_dead,
      ef.h_dead,
      gamma_h=ef.gamma_h or None,
    )
    gh_max = gh.amax(-1)
    cost_branch = gl - z0
    objective = torch.maximum(gh_max, cost_branch)
    loss = (objective + aux_loss).mean()
    est_stats: dict[str, torch.Tensor] = {}
    if self._train_estimator:  # ... and against the real state on buffer windows
      est_losses.append(self._sim_est_loss(start))
      est_loss = torch.stack(est_losses).mean()
      loss = loss + self._est_weight * est_loss
      est_stats = {
        "est_loss": est_loss.detach(),
        "est_loss_sim": est_losses[-1].detach(),
      }
    grad_norm = _optimize_step(
      self.actor_optimizers,
      loss,
      self.actor_params,
      1.0,
      cfg.grad_clip_value,
    )
    h_t = torch.stack(hs).detach()
    return {
      "return": ret.mean(),
      "objective": objective.mean().detach(),
      "constraint_return": gh_max.mean().detach(),
      "cost_return": gl.mean().detach(),
      "cost_branch_frac": (cost_branch > gh_max).float().mean().detach(),
      "imagined_unsafe_frac": (h_t.amax(-1) > 0).float().mean(),
      "grad_norm": grad_norm,
      **est_stats,
      **self._fit_critic(rollout, obs.detach()),
      **getattr(self.actor, "auxiliary_stats", lambda: {})(),
    }

  def _est_loss_of(self, est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    w = self._est_channel_weights
    diff = est - target.detach()
    return (w * diff.square()).sum(-1).mean() / w.sum()

  def _sample_est_window(self) -> dict[str, torch.Tensor]:
    """A real buffer window for the estimator, drawn outside the captured update."""
    env = self.wm_env
    window, padded = env.replay_buffer.sample_causal(
      env.history_length, self.cfg.batch_size
    )
    return {
      "est_sensor_window": window["actor_obs"],
      "est_pad_mask": padded,
      "est_state": window["state"][:, -1],
    }

  def _sim_est_loss(self, start: TensorDict) -> torch.Tensor:
    """Estimator reconstruction on real buffer windows, noised like the sim ring."""
    env = self.wm_env
    padded = start["est_pad_mask"]
    noisy = env.representation.add_proprio_noise(start["est_sensor_window"])
    first_real = (~padded).int().argmax(dim=1)
    rows = torch.arange(noisy.shape[0], device=noisy.device)
    shared = noisy[rows, first_real]
    noisy = torch.where(padded.unsqueeze(-1), shared.unsqueeze(1), noisy)
    target = env.representation.represent(start["est_state"])
    return self._est_loss_of(self.actor.estimate(noisy), target)

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    cfg, ef = self.cfg, self.ef
    steps = torch.stack(rollout)
    with torch.no_grad():
      vls, vhs = self.critic(steps)
      vl_last, vh_last = self.critic(last_obs)
      rl, rh = ef_lambda_returns(
        steps["cost"],
        steps["h"],
        torch.cat([vls, vl_last.unsqueeze(0)]),
        torch.cat([vhs, vh_last.unsqueeze(0)]),
        cfg.gamma,
        self._lam,
        steps["done"],
        self._vl_dead,
        ef.h_dead,
        gamma_h=ef.gamma_h or None,
      )
      rl = rl.clamp(0.0, self._vl_max)
    inputs = steps.select("critic", "budget").flatten(0, 1)
    rl, rh = rl.flatten(0, 1), rh.flatten(0, 1)
    perm = torch.randperm(len(rl) // 4 * 4, device=rl.device)
    self.critic.requires_grad_(True)
    losses_l, losses_h = [], []
    for _ in range(5):
      for idx in perm.view(4, -1):
        vl, vh = self.critic(inputs[idx])
        loss_l = (vl - rl[idx]).pow(2).mean()
        loss_h = (vh - rh[idx]).pow(2).mean()
        _optimize_step(
          self.critic_optimizers,
          loss_l + loss_h,
          self.critic.parameters(),
          max_norm=1.0,
        )
        losses_l.append(loss_l.detach())
        losses_h.append(loss_h.detach())
    return {
      "value_function": torch.stack(losses_l).mean(),
      "constraint_value_function": torch.stack(losses_h).mean(),
      "mean_vl": vls.mean(),
      "mean_vh": vhs.amax(-1).mean(),
    }

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + graph_state([self.critic], self.critic_optimizers)
