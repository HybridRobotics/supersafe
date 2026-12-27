"""SuperMimic's imagination env plus the budget, the constraints and the start point."""

from __future__ import annotations

from typing import Any

import torch
from supermimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from tensordict import TensorDict

from supersafe.inner.representation import pinned_wm_goal, widen_root_pos_reward
from supersafe.inner.start_point import origin_features, position_constraint


class EFHumanoidWorldModelEnv(MultiTaskWorldModelEnv):
  """SuperMimic's imagination env plus the budget and the constraints.

  ``step`` returns ``(obs, reward, term_prob, {"cost", "h"})``; the budget
  follows ``z' = clip((z - (r_max - r)) / gamma)`` and is ``obs["budget"]``.
  The obstacle subclass rolls its obstacle forward on the predicted robot and
  returns its constraints (``_advance_obstacle``).
  """

  def __init__(
    self,
    *,
    gamma: float,
    z_min: float,
    z_max: float,
    pin_start: bool = False,
    origin_noise: float | None = None,
    pos_limit: tuple[float, float, float] | None = None,
    root_pos_std: float = 0.0,
    **kwargs: Any,
  ) -> None:
    self.pin_start = pin_start
    # pos_limit: (limit, scale, floor) of the distance-from-start constraint; None = off.
    assert pos_limit is None or pin_start, "pos_limit needs global_pos_target=start"
    self.pos_limit = pos_limit
    self._pin_xy: torch.Tensor | None = None
    # Width of the global root-position reward; 0 = SuperMimic's own.
    self.root_pos_std = root_pos_std
    # origin_obs: per-episode observed start point (buffer field ``origin_xy``);
    # None = off.
    self.origin_noise = origin_noise
    self.origin_xy: torch.Tensor | None = None
    super().__init__(**kwargs)
    self.gamma = gamma
    self.z_min = z_min
    self.z_max = z_max
    self.budget = torch.zeros(self.num_envs, device=self.device)

  def _on_reset(self, batch: TensorDict) -> None:
    if self.pin_start:
      self.motion_start = batch["motion_start"].long()
    if self.origin_noise is not None:
      self.origin_xy = batch["origin_xy"]
    super()._on_reset(batch)

  def _update_goal(self) -> None:
    """``global_pos_target=start``: the reference root xy is pinned at the
    episode's first frame. Every reference body is shifted with it, so only the
    global root-position term (and the critic's anchor goal) change: body terms
    are re-anchored to the robot's root anyway, and the terminations look at
    height and tilt only."""
    if not self.pin_start:
      return super()._update_goal()
    times, root = self.motion_times, self.motion.root_pos_w
    pin_xy = root[self.motion_start][:, :2]
    self._pin_xy = pin_xy
    pos, quat, lin_vel, ang_vel = self.motion.body_state(times)
    shift = torch.cat(
      [pin_xy - root[times][:, :2], torch.zeros_like(pin_xy[:, :1])], -1
    )
    self._ref_body_state = (pos + shift.unsqueeze(1), quat, lin_vel, ang_vel)
    self._wm_goal_obs, self._actor_goal_obs = pinned_wm_goal(
      self.motion, times, self.aux_state, pin_xy
    )
    self._build_task_goals()

  def sample_initial_states(self) -> TensorDict:
    batch = super().sample_initial_states()
    batch["budget"] = self.z_min + (self.z_max - self.z_min) * torch.rand(
      self.num_envs, device=self.device
    )
    return batch

  def reset(self, batch: TensorDict | None = None) -> TensorDict:
    if batch is None:
      batch = self.sample_initial_states()
    self.budget = batch["budget"]
    return super().reset(batch)

  def get_observations(self) -> TensorDict:
    obs = super().get_observations()
    obs["budget"] = self.budget
    if self.origin_noise is not None:
      obs["origin"] = origin_features(
        self.origin_xy,
        self.aux_state[..., :3],
        self.aux_state[..., 3:7],
        self.origin_noise,
      )
    return obs

  def _wm_step(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
    aux_state, rep_state, joint_state, term_prob, reward = super()._wm_step(*args)
    if self.root_pos_std > 0:
      reward = widen_root_pos_reward(
        reward,
        aux_state,
        rep_state,
        self._ref_body_state[0][..., 0, :],
        self.representation.num_bodies,
        self.root_pos_std,
        self.representation.dt,
      )
    return aux_state, rep_state, joint_state, term_prob, reward

  def _advance_obstacle(self) -> torch.Tensor:
    """Move the obstacle one step on the predicted robot; its constraints (B, P)."""
    raise NotImplementedError

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    _, reward, term_prob, _ = super().step(actions)
    h = self._advance_obstacle()
    cost = self.max_step_reward - reward
    self.budget = ((self.budget - cost) / self.gamma).clamp(self.z_min, self.z_max)
    return (
      self.get_observations(),
      reward,
      term_prob,
      {"cost": cost, "h": self._with_pos_h(h)},
    )

  def _with_pos_h(self, h: torch.Tensor) -> torch.Tensor:
    """Append the distance-from-start constraint (pos_limit) to the scenario's ``h``."""
    if self.pos_limit is None:
      return h
    limit, scale, floor = self.pos_limit
    return torch.cat(
      [
        h,
        position_constraint(self.aux_state[..., :2], self._pin_xy, limit, scale, floor),
      ],
      -1,
    )
