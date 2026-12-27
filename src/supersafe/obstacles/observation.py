"""What the actor sees of an obstacle: a delayed, noisy history of its points.

The obstacle kinematics (ball.py, ground_stick.py) keep their own short history for
the critics. For the actor (and the z student, which reads the actor's features)
this module keeps a separate rolling history of the obstacle's newest points,
``frames + delay_max`` long, and hands out ``frames`` of them:

* delay: per episode ``d ~ U{0..delay_max}`` control steps; the actor sees frames
  ``d .. d + frames - 1`` (newest first), as a motion-capture pipeline with that
  latency would deliver them.
* noise: every point coordinate gets ``U(-noise, noise)`` [m], redrawn every step
  and every frame (optical mocap is millimetre-level; the default run setting is
  3 mm).

The noisy, delayed points are expressed in the robot's root (pelvis) frame by the
caller. The state lives in the replay buffer (``obs_hist``, ``obs_delay``), so
imagination starts from the simulator's history and keeps rolling it forward.
"""

from __future__ import annotations

import torch


def obs_init(
  newest: torch.Tensor, frames: int, delay_max: int
) -> dict[str, torch.Tensor]:
  """``newest`` (B, W) -> a history of ``frames + delay_max`` copies and a fresh delay."""
  n = newest.shape[0]
  hist = newest.unsqueeze(1).expand(n, frames + delay_max, newest.shape[-1]).clone()
  delay = torch.randint(0, delay_max + 1, (n,), device=newest.device).float()
  return {"obs_hist": hist, "obs_delay": delay}


def obs_push(
  state: dict[str, torch.Tensor], newest: torch.Tensor
) -> dict[str, torch.Tensor]:
  hist = torch.cat([newest.unsqueeze(1), state["obs_hist"][:, :-1]], dim=1)
  return {"obs_hist": hist, "obs_delay": state["obs_delay"]}


def obs_reset_where(
  state: dict[str, torch.Tensor], fresh: dict[str, torch.Tensor], reset: torch.Tensor
) -> dict[str, torch.Tensor]:
  return {
    k: torch.where(reset.view(-1, *([1] * (v.dim() - 1))), fresh[k], v)
    for k, v in state.items()
  }


def obs_view(state: dict[str, torch.Tensor], frames: int, noise: float) -> torch.Tensor:
  """The actor's (B, frames, W) window: delayed by ``obs_delay``, plus uniform noise."""
  hist = state["obs_hist"]
  idx = state["obs_delay"].long().unsqueeze(1) + torch.arange(
    frames, device=hist.device
  )
  view = hist.gather(1, idx.unsqueeze(-1).expand(-1, -1, hist.shape[-1]))
  if noise > 0:
    view = view + noise * (2 * torch.rand_like(view) - 1).detach()
  return view


def points_in_root(
  view: torch.Tensor, root_pos: torch.Tensor, root_quat: torch.Tensor
) -> torch.Tensor:
  """(B, K, 3m) world points -> (B, K * 3m) in the root frame (the actor's layout)."""
  from mjlab.utils.lab_api.math import quat_apply_inverse

  b, k, w = view.shape
  pts = view.view(b, k, w // 3, 3) - root_pos[:, None, None]
  q = root_quat[:, None, None].expand(b, k, w // 3, 4)
  return quat_apply_inverse(q, pts).flatten(1)
