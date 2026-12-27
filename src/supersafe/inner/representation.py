"""What SuperSafe needs from SuperMimic's state representations beyond their own API."""

from __future__ import annotations

import torch
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.representations import (
  GenCoordRepresentation,
  MaxCoordRepresentation,
  StateRepresentation,
  _compiled_assemble_goal,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.utils.maxcoord_helpers import world_frame_bodies

# Nominal errors of the estimator channels the world-model loss scores only through the
# integrated root pose. Gencoord: z(1), g_b(3), v_b(3), w_b(3). Maxcoord: height(1), up(3).
_GENCOORD_ROOT_NOMINALS = (0.1,) + (0.1,) * 3 + (1.0,) * 3 + (3.14,) * 3
_MAXCOORD_HEIGHT_NOMINAL = 0.1
_MAXCOORD_UP_NOMINAL = 0.1


def estimator_weights(
  rep: StateRepresentation, device: torch.device | str
) -> torch.Tensor:
  """Bryson weights (1 / nominal error^2) of every ``rep_state`` channel, for the
  state estimator's loss."""
  nominals = WorldModelLearnerCfg()

  def block(width: int, nominal: float) -> torch.Tensor:
    return torch.full((width,), 1.0 / nominal**2, device=device)

  if isinstance(rep, GenCoordRepresentation):
    root = torch.tensor([1.0 / n**2 for n in _GENCOORD_ROOT_NOMINALS], device=device)
    n = rep.num_joints
    return torch.cat(
      [
        root,
        block(n, nominals.nominal_error_joint_pos),
        block(n, nominals.nominal_error_joint_vel),
      ]
    )
  if isinstance(rep, MaxCoordRepresentation):
    b = rep.num_bodies
    widths = {"body_pos": 3, "body_rot": 6, "body_vel": 3, "body_avel": 3}
    blocks = [
      block(w * b, getattr(nominals, rep.LOSS_WEIGHT_CONFIG[k]))
      for k, w in widths.items()
    ]
    blocks += [block(1, _MAXCOORD_HEIGHT_NOMINAL), block(3, _MAXCOORD_UP_NOMINAL)]
    return torch.cat(blocks)
  raise TypeError(f"no estimator weights for {type(rep).__name__}")


def pinned_wm_goal(
  motion, motion_times: torch.Tensor, aux_state: torch.Tensor, pin_xy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """``StateRepresentation.compute_wm_goal`` with the anchor window's xy replaced by
  ``pin_xy`` (B, 2): the goal of in-place tracking."""
  content = motion_goal_window(motion, motion_times)
  target_pos, target_quat = motion_anchor_window(motion, motion_times)
  xy = pin_xy.unsqueeze(1).expand(-1, target_pos.shape[1], 2)
  target_pos = torch.cat([xy, target_pos[..., 2:]], dim=-1)
  return _compiled_assemble_goal(
    content, aux_state[..., :3], aux_state[..., 3:7], target_pos, target_quat
  )


ROOT_POS_WEIGHT, ROOT_POS_STD = 0.5, 0.3
"""The global root-position term of SuperMimic's ``maxcoord_wm_reward``."""


def widen_root_pos_reward(
  reward: torch.Tensor,
  aux_state: torch.Tensor,
  rep_state: torch.Tensor,
  target_pos: torch.Tensor,
  num_bodies: int,
  std: float,
  dt: float,
) -> torch.Tensor:
  """The world-model reward with the root-position kernel's width changed from
  SuperMimic's ``ROOT_POS_STD`` to ``std``. The root body's position is computed as in
  ``maxcoord_wm_reward``, so values and gradients match a reward built with ``std``."""
  root_pos = world_frame_bodies(aux_state, rep_state, num_bodies)[0][..., 0, :]
  err = (root_pos - target_pos).pow(2).sum(-1)
  change = torch.exp(-err / std**2) - torch.exp(-err / ROOT_POS_STD**2)
  return reward + dt * ROOT_POS_WEIGHT * change
