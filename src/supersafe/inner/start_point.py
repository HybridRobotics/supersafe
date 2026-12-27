"""In-place tracking and the episode's start point (``--sim2real``)."""

from __future__ import annotations

from typing import Any

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

# --- global_pos_target = "start": the in-place reward ---------------------------


def track_start_frames(command) -> None:
  """Record each env's episode start frame (and the clip root xy there) on the
  motion command: every reset goes through ``set_time_steps(env_ids, frames)``,
  the per-step advance through ``set_time_steps(slice(None), ...)``."""
  if getattr(command, "_ef_start_tracked", False):
    return
  orig = command.set_time_steps
  anchor = command.motion_anchor_body_index

  def set_time_steps(env_ids, frames):
    orig(env_ids, frames)
    if not isinstance(env_ids, slice):
      command._ef_start_frames[env_ids] = frames
      command._ef_start_xy[env_ids] = command._body_state(frames)[0][:, anchor, :2]

  command._ef_start_frames = command.time_steps.clone()
  command._ef_start_xy = command._body_state(command.time_steps)[0][
    :, anchor, :2
  ].clone()
  command.set_time_steps = set_time_steps
  command._ef_start_tracked = True


def motion_start_anchor_position_error_exp(
  env, command_name: str, std: float
) -> torch.Tensor:
  """As mjlab's ``motion_global_anchor_position_error_exp`` with the clip's root xy
  pinned at the episode's first frame (height from the clip)."""
  command = env.command_manager.get_term(command_name)
  target = command.anchor_pos_w
  if getattr(command, "_ef_start_tracked", False):
    xy = command._ef_start_xy + env.scene.env_origins[:, :2]
    target = torch.cat([xy, target[:, 2:]], dim=-1)
  error = torch.sum(torch.square(target - command.robot_anchor_pos_w), dim=-1)
  return torch.exp(-error / std**2)


def apply_global_pos_target(env_cfg: Any, target: str, std: float = 0.0) -> None:
  """Swap the simulator's global root-position reward for the in-place one and,
  with ``std > 0``, set its width (the world model's is set on the representation)."""
  if std > 0:
    env_cfg.rewards["motion_global_root_pos"].params["std"] = std
  if target == "reference":
    return
  if target != "start":
    raise ValueError(f"global_pos_target must be reference or start, got {target!r}")
  env_cfg.rewards[
    "motion_global_root_pos"
  ].func = motion_start_anchor_position_error_exp


# --- origin_obs: the episode's start point as an actor input ----------------------


def position_constraint(
  root_xy: torch.Tensor,
  start_xy: torch.Tensor,
  limit: float,
  scale: float,
  floor: float,
) -> torch.Tensor:
  """(B, 1): ``(|root_xy - start_xy| - limit) / scale``, clipped below at ``floor``."""
  d = ((root_xy - start_xy).pow(2).sum(-1, keepdim=True) + 1e-8).sqrt()
  return ((d - limit) / scale).clamp(min=floor)


def sample_origin_bias(n: int, radius: float, device) -> torch.Tensor:
  """(n, 2) offsets, uniform on the disk of ``radius``."""
  r = radius * torch.rand(n, device=device).sqrt()
  a = 2 * torch.pi * torch.rand(n, device=device)
  return torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)


def origin_features(
  origin_xy: torch.Tensor, root_pos: torch.Tensor, root_quat: torch.Tensor, noise: float
) -> torch.Tensor:
  """The start point as the actor sees it, (B, 2): the point (origin xy, root
  height) in the root frame, as the obstacles' ``points_in_root``, its xy, plus
  uniform noise. Differentiable in the root pose (imagination)."""
  p = torch.cat([origin_xy, root_pos[..., 2:3]], -1) - root_pos
  f = quat_apply_inverse(root_quat, p)[..., :2]
  if noise > 0:
    f = f + noise * (2 * torch.rand_like(f) - 1).detach()
  return f
