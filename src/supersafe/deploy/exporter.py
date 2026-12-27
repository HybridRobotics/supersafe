"""ONNX export of a SuperSafe policy: mjlab's motion-tracking contract plus the obstacle
and the safety budget. Graph: ``(obs, time_step, obstacle, ball_valid [, origin,
torso_valid]) -> (actions, z, joint_pos, ..., body_ang_vel_w)``, the budget network
(z student) inside the graph at a fixed level. See ``docs/deploy.md``.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from supermimic.representations import term_major_to_temporal
from supermimic.runners.exporter import _MOTION_OUTPUT_NAMES

EF_INPUT_NAMES = ["obs", "time_step", "obstacle", "ball_valid"]
EF_ORIGIN_INPUT_NAMES = ["origin", "torso_valid"]
EF_OUTPUT_NAMES = ["actions", "z", *_MOTION_OUTPUT_NAMES[1:]]

# Obstacle lost (ball_valid = 0, or a non-finite obstacle input): z = 0 (tracking only) and
# the actor sees a placeholder obstacle that never attacks.
# Ball: orbiting the pelvis in its own frame, never thrown, as the training ball between
# throws (orbit radius 1.3-1.6 m, 0.6-1.6 rad/s); its history is consistent (phase from time_step).
LOST_BALL_RADIUS, LOST_BALL_HEIGHT, LOST_BALL_RATE = (
  1.45,
  0.35,
  1.0,
)  # [m], [m above the pelvis], [rad/s]
# Ground stick: waiting 3 m in front of the robot, across its path (closest point
# (3, 0, 0.05 - 0.78) in the pelvis frame, yaw 90 deg: cos 2a = -1, sin 2a = 0).
LOST_LINE = (3.0, 0.0, -0.73, -1.0, 0.0)


def _lost_ball(time_step: torch.Tensor, k: torch.Tensor, dt: float) -> torch.Tensor:
  """(B, 1) frame index -> (B, 3K) placeholder ball history, newest first, pelvis frame."""
  th = LOST_BALL_RATE * dt * (time_step - k)  # (B, K): frames t, t-1, ..., t-K+1
  xyz = torch.stack(
    [
      LOST_BALL_RADIUS * torch.cos(th),
      LOST_BALL_RADIUS * torch.sin(th),
      torch.full_like(th, LOST_BALL_HEIGHT),
    ],
    -1,
  )
  return xyz.flatten(1)


def _lost_line(time_step: torch.Tensor, k: torch.Tensor, dt: float) -> torch.Tensor:
  del dt
  f = torch.tensor(LOST_LINE, dtype=torch.float32, device=time_step.device)
  return f.expand(time_step.shape[0], k.shape[0], 5).reshape(time_step.shape[0], -1)


EF_OBSTACLES = {
  # name: (placeholder, values per frame, layout, placeholder text)
  "ball": (
    _lost_ball,
    3,
    "ball centre xyz, {frames} frames 0.02 s apart, newest first, robot pelvis (root) frame",
    f"a ball orbiting the pelvis, never thrown (radius {LOST_BALL_RADIUS} m, {LOST_BALL_HEIGHT} m "
    f"above the pelvis, {LOST_BALL_RATE} rad/s, phase from time_step)",
  ),
  "ground_stick": (
    _lost_line,
    5,
    "per frame [closest point of the stick's line to the pelvis xyz, cos 2a, sin 2a] with a "
    "the line's yaw, {frames} frames 0.02 s apart, newest first, robot pelvis (root) frame",
    "the stick waiting 3 m in front of the robot, across its path, never sweeping",
  ),
}


class SuperSafeDeploy(nn.Module):
  """SuperSafe actor (+ z student) of one clip, with the clip's reference baked in."""

  def __init__(
    self,
    actor: nn.Module,
    student: nn.Module | None,
    level: float | None,
    z_fixed: float | None,
    widths: list[int],
    motion,
    s: int,
    e: int,
    obstacle: str,
    obstacle_dim: int,
    dt: float,
  ) -> None:
    super().__init__()
    self.obs_normalizer = actor.obs_normalizer
    self.estimator = actor.estimator
    self.est_raw_frames = actor.est_raw_frames
    self.lost_fn, per_frame, _, _ = EF_OBSTACLES[obstacle]
    self.goal_normalizer = actor.goal_normalizers["motion"]
    self.encoder = actor.encoders["motion"]
    self.decoder = actor.decoder
    self.budget_encoder = actor.budget_encoder
    self.extra_normalizer = actor.extra_normalizer
    self.has_origin = getattr(actor, "has_origin", False)
    if self.has_origin:
      self.origin_normalizer = actor.origin_normalizer
    self.student = student
    self.widths, self.H = widths, actor.history_length
    self.hist_size = self.H * sum(widths)
    self.register_buffer("level", torch.tensor([0.0 if level is None else level]))
    self.register_buffer("z_fixed", torch.tensor([0.0 if z_fixed is None else z_fixed]))
    frames = torch.arange(s, e, device=motion.joint_pos.device)
    bp, bq, bv, bw = motion.body_state(frames)
    for k, v in (
      ("_joint_pos", motion.joint_pos[s:e]),
      ("_joint_vel", motion.joint_vel[s:e]),
      ("_body_pos_w", bp),
      ("_body_quat_w", bq),
      ("_body_lin_vel_w", bv),
      ("_body_ang_vel_w", bw),
    ):
      self.register_buffer(k, v.detach().float().cpu())
    self.T = e - s
    self.dt = dt
    self.register_buffer(
      "_k", torch.arange(obstacle_dim // per_frame, dtype=torch.float32)
    )

  def _history_block(self, history: torch.Tensor) -> torch.Tensor:
    hn = self.obs_normalizer(history)
    if self.estimator is None:
      return hn.flatten(start_dim=1)
    est = self.estimator(hn.flatten(start_dim=1))
    recent = hn[:, self.H - self.est_raw_frames :].flatten(start_dim=1)
    return torch.cat([est, recent], dim=-1)

  def forward(
    self,
    obs: torch.Tensor,
    time_step: torch.Tensor,
    obstacle: torch.Tensor,
    ball_valid: torch.Tensor,
    origin: torch.Tensor | None = None,
    torso_valid: torch.Tensor | None = None,
  ):
    history = term_major_to_temporal(obs[..., : self.hist_size], self.widths, self.H)
    goal = obs[..., self.hist_size :]
    hn = self._history_block(history)
    latent = torch.tanh(self.encoder(self.goal_normalizer(goal)))
    valid = (ball_valid[:, 0] > 0.5) & torch.isfinite(obstacle).all(-1)
    if self.has_origin:  # the pelvis pose frames both the obstacle and the origin
      torso = (torso_valid[:, 0] > 0.5) & torch.isfinite(origin).all(-1)
      valid = valid & torso
    # Where, not a blend: a NaN obstacle must not leak into the graph.
    obstacle = torch.where(
      valid.unsqueeze(-1), obstacle, self.lost_fn(time_step.float(), self._k, self.dt)
    )
    seen = [self.extra_normalizer(obstacle)]
    if self.has_origin:  # robot lost: "at the start" (0, 0), no pull back; obstacle lost alone: origin kept
      seen.append(
        self.origin_normalizer(
          torch.where(torso.unsqueeze(-1), origin, torch.zeros_like(origin))
        )
      )
    if self.student is not None:
      z = self.student(
        torch.cat([latent, hn, *seen], -1), self.level.expand(obs.shape[0])
      )
    else:
      z = self.z_fixed.expand(obs.shape[0])
    z = torch.where(valid, z, torch.zeros_like(z))
    a = self.decoder(torch.cat([latent, hn, self.budget_encoder(z), *seen], -1))
    t = torch.clamp(time_step.long().squeeze(-1), 0, self.T - 1)
    return (
      a,
      z.unsqueeze(-1),
      self._joint_pos[t],
      self._joint_vel[t],
      self._body_pos_w[t],
      self._body_quat_w[t],
      self._body_lin_vel_w[t],
      self._body_ang_vel_w[t],
    )


def ef_input_names(module: nn.Module) -> list[str]:
  return EF_INPUT_NAMES + (
    EF_ORIGIN_INPUT_NAMES if getattr(module, "has_origin", False) else []
  )


def export_supersafe(
  module: SuperSafeDeploy, path: str, obs_dim: int, obstacle_dim: int, metadata: dict
) -> None:
  """Write one SuperSafe ONNX (batch dimension dynamic) with ``metadata`` attached."""
  m = copy.deepcopy(module).cpu().eval()
  names = ef_input_names(m)
  dummy = (
    torch.zeros(1, obs_dim),
    torch.zeros(1, 1),
    torch.zeros(1, obstacle_dim),
    torch.ones(1, 1),
  )
  if m.has_origin:
    dummy = (*dummy, torch.zeros(1, 2), torch.ones(1, 1))
  torch.onnx.export(
    m,
    dummy,
    path,
    export_params=True,
    opset_version=18,
    input_names=names,
    output_names=EF_OUTPUT_NAMES,
    dynamic_axes={k: {0: "batch"} for k in [*names, *EF_OUTPUT_NAMES]},
    dynamo=False,
  )
  attach_metadata_to_onnx(path, metadata)
