"""A very long stick sliding on the ground through the G1's feet.

A horizontal stick (radius ``stick_radius``, axis ``height`` above the ground,
``length`` 20 m: effectively endless, the robot cannot step around it) moves
perpendicular to itself across the ground. Between sweeps it waits
``start_dist`` before the robot's (lagged) pelvis on the side of the next sweep,
following it. Every ``strike_period`` it sweeps: the direction is frozen at
launch (no gradient: the robot can only get its feet out of the way, it cannot
steer the stick), it moves at the episode's strike speed through the point
under the pelvis and on until it is ``exit_dist`` past it; then it parks for the
next sweep from a new direction (uniform over 360 degrees). The robot has to
hop, or lift its feet in turn, to let it pass.

The stick is stored as a 20 m segment (its two ends). Each corridor point ``i``
(corridors.py; the paper uses ``body16_feet``, sole spheres instead of the ankle
spheres) has a radius ``r_i``: ``h_i = (r_i + r_stick - d_i) / h_scale`` with ``d_i``
the distance from the point to the segment, clipped below at ``h_floor``. In
imagination the bodies come from the world model and the stick is rolled out
analytically on top of them.

The actor does not see the far-away ends: per frame it sees the stick's closest
point to the pelvis (xyz, root frame) and the stick's direction as
``(cos 2a, sin 2a)`` of its yaw ``a`` in the root frame. A line has no head or
tail; the doubled angle is the same for both orientations and continuous as the
robot turns. On hardware: markers anywhere along the stick (no labelling
needed), a line fit, then the same two quantities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse
from supermimic.replay_buffer import FieldSpec
from supermimic.utils.maxcoord_helpers import world_frame_bodies
from tensordict import TensorDict

from supersafe.inner.runner import SuperSafeRunner
from supersafe.inner.world_model_env import EFHumanoidWorldModelEnv
from supersafe.obstacles.ball import ROOT, strike_bins
from supersafe.obstacles.corridors import CorridorSpec
from supersafe.obstacles.observation import (
  obs_init,
  obs_push,
  obs_reset_where,
  obs_view,
)

# Per episode: strike period, strike speed.
NUM_PARAMS = 2
# Actor features per frame: closest point (3), cos 2a, sin 2a.
FEAT = 5


@dataclass
class GroundStickCfg:
  """The ground stick; the defaults are the paper's. Saved as ``ground_stick.json``."""

  stick_radius: float = 0.03
  core_radius: float = 0.16
  """Corridor radius of the pelvis and torso."""
  limb_radius: float = 0.10
  """Corridor radius of every other corridor point."""
  h_scale: float = 0.2
  h_floor: float = -0.25
  history: int = 5
  """Stick positions kept for the critics' features."""
  length: float = 20.0
  height_min: float = 0.03
  height_max: float = 0.08
  """Height of the stick's axis above the ground [m], per sweep."""
  start_dist: float = 3.0
  """Waiting distance before the pelvis (horizontal) on the side of the next sweep."""
  exit_dist: float = 1.5
  """A sweep ends this far past the pelvis."""
  follow_tau: float = 0.25
  """Lag [s] of the point the waiting stick (and the next sweep) is placed about."""
  strike_period_min: float = 2.5
  strike_period_max: float = 4.0
  strike_speed_min: float = 2.0
  strike_speed_max: float = 5.0
  """Sweep speed [m/s] per episode (log-uniform)."""
  strike_speed_fixed: float = 0.0
  """> 0: every episode uses this sweep speed (evaluation)."""
  train_margin: float = 0.04
  """Constraint tightening [m] in imagination, as the ball's."""

  # Settings of features this release does not have (see humanoid.cfg_from_json).
  RETIRED: ClassVar[dict] = {"pivot_dist_min": 0.0, "pivot_dist_max": 0.0}


def _u(n: int, lo: float, hi: float, dev) -> torch.Tensor:
  return lo + (hi - lo) * torch.rand(n, device=dev)


def _speed(cfg: GroundStickCfg, n: int, dev) -> torch.Tensor:
  if cfg.strike_speed_fixed > 0:
    return torch.full((n,), cfg.strike_speed_fixed, device=dev)
  return torch.exp(
    _u(n, math.log(cfg.strike_speed_min), math.log(cfg.strike_speed_max), dev)
  )


def _segment(
  cfg: GroundStickCfg,
  center: torch.Tensor,
  psi: torch.Tensor,
  s: torch.Tensor,
  height: torch.Tensor,
) -> torch.Tensor:
  """The stick's two ends (B, 6): a line at ``height``, perpendicular to the motion
  direction ``psi``, through ``center_xy + s * (cos psi, sin psi)``."""
  u = torch.stack([torch.cos(psi), torch.sin(psi)], -1)
  d = torch.stack([-torch.sin(psi), torch.cos(psi)], -1)
  mid = center[:, :2] + s.unsqueeze(-1) * u
  z = height.unsqueeze(-1)
  a = torch.cat([mid - 0.5 * cfg.length * d, z], -1)
  b = torch.cat([mid + 0.5 * cfg.length * d, z], -1)
  return torch.cat([a, b], -1)


def sample_stick(cfg: GroundStickCfg, pelvis: torch.Tensor) -> dict[str, torch.Tensor]:
  n, dev = pelvis.shape[0], pelvis.device
  params = torch.stack(
    [_u(n, cfg.strike_period_min, cfg.strike_period_max, dev), _speed(cfg, n, dev)], -1
  )
  psi = _u(n, 0.0, 2 * math.pi, dev)
  height = _u(n, cfg.height_min, cfg.height_max, dev)
  center = pelvis.detach().clone()
  s = torch.full((n,), -cfg.start_dist, device=dev)
  seg = _segment(cfg, center, psi, s, height)
  return {
    "hist": seg.unsqueeze(1).repeat(1, cfg.history, 1),
    "clock": _u(n, 0.0, 1.0, dev) * params[:, 0],
    "params": params,
    "center": center,
    "aim": center[:, :2].clone(),
    "psi": psi,
    "s": s,
    "height": height,
    "striking": torch.zeros(n, device=dev),
  }


def stick_step(
  cfg: GroundStickCfg, stick: dict[str, torch.Tensor], pelvis: torch.Tensor, dt: float
) -> dict[str, torch.Tensor]:
  """Advance one control step. The waiting stick follows the lagged pelvis (with
  gradient, as the ball's orbit); a sweep is frozen at launch."""
  params = stick["params"]
  if cfg.follow_tau > 0:
    center = stick["center"] + (dt / cfg.follow_tau) * (pelvis - stick["center"])
  else:
    center = pelvis
  striking = stick["striking"] > 0.5
  clock = torch.remainder(stick["clock"] + dt, params[:, 0])
  launch = (~striking) & (clock < stick["clock"])
  s = torch.where(striking, stick["s"] + params[:, 1] * dt, stick["s"])
  done = striking & (s > cfg.exit_dist)
  n, dev = clock.shape[0], clock.device
  psi = torch.where(done, _u(n, 0.0, 2 * math.pi, dev), stick["psi"])
  height = torch.where(
    done, _u(n, cfg.height_min, cfg.height_max, dev), stick["height"]
  )
  s = torch.where(done | ~striking, torch.full_like(s, -cfg.start_dist), s)
  striking = (striking & ~done) | launch
  aim = torch.where(launch.unsqueeze(-1), center[:, :2].detach(), stick["aim"])
  # Waiting: placed about the lagged pelvis; sweeping: about the aim frozen at launch.
  base = torch.where(
    striking.unsqueeze(-1), torch.cat([aim, center[:, 2:]], -1), center
  )
  seg = _segment(cfg, base, psi, s, height)
  return {
    "hist": torch.cat([seg.unsqueeze(1), stick["hist"][:, :-1]], dim=1),
    "clock": clock,
    "params": params,
    "center": center,
    "aim": aim,
    "psi": psi,
    "s": s,
    "height": height,
    "striking": striking.float(),
  }


def segment_distance(
  body_pos_w: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
  """Distance (B, N) from the points ``body_pos_w`` (B, N, 3) to the segments a-b (B, 3)."""
  ab = (b - a).unsqueeze(1)
  ap = body_pos_w - a.unsqueeze(1)
  t = ((ap * ab).sum(-1) / (ab.pow(2).sum(-1) + 1e-12)).clamp(0.0, 1.0)
  return ((ap - t.unsqueeze(-1) * ab).pow(2).sum(-1) + 1e-8).sqrt()


def stick_constraint(
  cfg: GroundStickCfg, body_pos_w: torch.Tensor, seg: torch.Tensor, radii: torch.Tensor
) -> torch.Tensor:
  """``h_i`` (B, num_points): positive inside point i's corridor. ``seg`` (B, 6)
  holds the stick's two ends."""
  d = segment_distance(body_pos_w, seg[:, :3], seg[:, 3:])
  return ((radii + cfg.stick_radius - d) / cfg.h_scale).clamp(min=cfg.h_floor)


def clearance(
  cfg: GroundStickCfg, body_pos_w: torch.Tensor, seg: torch.Tensor, radii: torch.Tensor
) -> torch.Tensor:
  """Smallest surface gap between the stick and any corridor [m]."""
  d = segment_distance(body_pos_w, seg[:, :3], seg[:, 3:])
  return (d - radii - cfg.stick_radius).amin(-1)


def line_features(
  view: torch.Tensor, root_pos: torch.Tensor, root_quat: torch.Tensor
) -> torch.Tensor:
  """(B, K, 6) stick ends (world) -> (B, K * 5): closest point to the root and
  (cos 2a, sin 2a) of the stick's yaw, both in the root frame."""
  b, k, _ = view.shape
  pts = view.view(b, k, 2, 3) - root_pos[:, None, None]
  q = root_quat[:, None, None].expand(b, k, 2, 4)
  p = quat_apply_inverse(q, pts)
  a, e = p[:, :, 0], p[:, :, 1]
  d = e - a
  d = d / (d.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()
  closest = a - (a * d).sum(-1, keepdim=True) * d
  yaw = torch.atan2(d[..., 1], d[..., 0])
  return torch.cat(
    [closest, torch.cos(2 * yaw).unsqueeze(-1), torch.sin(2 * yaw).unsqueeze(-1)], -1
  ).flatten(1)


def critic_extra_dim(cfg: GroundStickCfg) -> int:
  # closest point (3), cos/sin 2a (2), sweep direction (2), speed, striking, s,
  # clock, to next, height (6), [lagged centre (3)]
  return 13 + (3 if cfg.follow_tau > 0 else 0)


def critic_features(cfg, stick, root_pos, root_quat, dt) -> torch.Tensor:
  del dt
  line = line_features(stick["hist"][:, :1], root_pos, root_quat)
  u = torch.stack(
    [torch.cos(stick["psi"]), torch.sin(stick["psi"]), torch.zeros_like(stick["psi"])],
    -1,
  )
  u_r = quat_apply_inverse(root_quat, u)[:, :2]
  params = stick["params"]
  feats = [
    line,
    u_r,
    params[:, 1:2] / 4.0,
    stick["striking"].unsqueeze(-1),
    stick["s"].unsqueeze(-1),
    stick["clock"].unsqueeze(-1),
    (params[:, 0] - stick["clock"]).unsqueeze(-1),
    stick["height"].unsqueeze(-1),
  ]
  if cfg.follow_tau > 0:
    feats.append(quat_apply_inverse(root_quat, stick["center"] - root_pos))
  return torch.cat(feats, -1)


# Stick state <-> replay buffer, under ``stick_<field>``: field -> width (0 = scalar).
_STATE = {
  "clock": 0,
  "params": NUM_PARAMS,
  "center": 3,
  "aim": 2,
  "psi": 0,
  "s": 0,
  "height": 0,
  "striking": 0,
}


def stick_from_batch(batch: TensorDict, history: int) -> dict[str, torch.Tensor]:
  out = {"hist": batch["stick_hist"].view(-1, history, 6)}
  out.update({k: batch[f"stick_{k}"] for k in _STATE})
  return out


class EFGroundStickWorldModelEnv(EFHumanoidWorldModelEnv):
  """Imagination with the stick: robot from the world model, stick analytic."""

  def __init__(
    self,
    *,
    stick_cfg: GroundStickCfg,
    radii: torch.Tensor,
    spec: CorridorSpec,
    obs_view: tuple[int, float],
    **kwargs: Any,
  ) -> None:
    self.stick_cfg = stick_cfg
    self.radii = radii
    self.spec = spec
    self.obs_frames, self.obs_noise = obs_view
    super().__init__(**kwargs)
    self.stick: dict[str, torch.Tensor] = {}
    self.stick_obs: dict[str, torch.Tensor] = {}

  def reset(self, batch: TensorDict | None = None) -> TensorDict:
    if batch is None:
      batch = self.sample_initial_states()
    self.stick = stick_from_batch(batch, self.stick_cfg.history)
    self.stick_obs = {
      "obs_hist": batch["stick_obs_hist"].unflatten(-1, (-1, 6)),
      "obs_delay": batch["stick_obs_delay"],
    }
    return super().reset(batch)

  def _body_pos_w(self) -> torch.Tensor:
    """Corridor points (B, P, 3); point 0 is the pelvis in every corridor set."""
    pos, rot, _, _ = world_frame_bodies(
      self.aux_state, self.rep_state, self.representation.num_bodies
    )
    return self.spec.points(pos, rot)

  def _critic_obs(self) -> torch.Tensor:
    root_pos, root_quat = self.aux_state[..., :3], self.aux_state[..., 3:7]
    extra = critic_features(
      self.stick_cfg, self.stick, root_pos, root_quat, self.representation.dt
    )
    return torch.cat([super()._critic_obs(), extra], dim=-1)

  def get_observations(self) -> TensorDict:
    obs = super().get_observations()
    root_pos, root_quat = self.aux_state[..., :3], self.aux_state[..., 3:7]
    view = obs_view(self.stick_obs, self.obs_frames, self.obs_noise)
    obs["stick"] = line_features(view, root_pos, root_quat)
    return obs

  def _advance_obstacle(self) -> torch.Tensor:
    body = self._body_pos_w()
    self.stick = stick_step(
      self.stick_cfg, self.stick, body[:, ROOT], self.representation.dt
    )
    self.stick_obs = obs_push(self.stick_obs, self.stick["hist"][:, 0])
    return stick_constraint(
      self.stick_cfg,
      body,
      self.stick["hist"][:, 0],
      self.radii + self.stick_cfg.train_margin,
    )


class EFGroundStickRunner(SuperSafeRunner):
  """``SuperSafeRunner`` with the ground stick."""

  _wm_env_cls = EFGroundStickWorldModelEnv
  obstacle_name = "ground_stick"

  def __init__(self, *args: Any, stick_cfg: GroundStickCfg, **kwargs: Any) -> None:
    self.stick_cfg = stick_cfg
    super().__init__(*args, **kwargs)
    full = self.env.get_observations()["full_state"].to(self.device)
    self.stick = sample_stick(stick_cfg, self._pelvis_pos(full))
    self.stick_obs = self._fresh_obs()
    # steps, collisions, sweep steps, sweep collisions; per sweep-speed bin: steps
    # and collisions.
    self._bins = strike_bins(stick_cfg)
    self._stick_acc = torch.zeros(4 + 2 * len(self._bins), device=self.device)

  def _radii(self) -> torch.Tensor:
    return self._spec().radii

  def _spec(self) -> CorridorSpec:
    return self._corridor_spec(self.stick_cfg.core_radius, self.stick_cfg.limb_radius)

  def corridor_points_full(self, full: torch.Tensor) -> torch.Tensor:
    """Corridor points (B, P, 3) of simulator full states (eval and statistics)."""
    return self._spec().points(*self._body_frames(full))

  def _fresh_obs(self) -> dict[str, torch.Tensor]:
    ef = self.ef
    return obs_init(self.stick["hist"][:, 0], ef.obs_frames, ef.obs_delay_max)

  def _body_pos(self, full: torch.Tensor) -> torch.Tensor:
    return full[..., : self._representation.num_bodies * 3].unflatten(-1, (-1, 3))

  def _pelvis_pos(self, full: torch.Tensor) -> torch.Tensor:
    return self._body_pos(full)[:, ROOT]

  # --- hooks ---------------------------------------------------------------

  def _wm_env_kwargs(self) -> dict[str, Any]:
    return {
      "stick_cfg": self.stick_cfg,
      "radii": self._radii(),
      "spec": self._spec(),
      "obs_view": (self.ef.obs_frames, self.ef.obs_noise),
    }

  def _num_constraints(self) -> int:
    return self._spec().num_points

  def _actor_extra(self) -> tuple[str, int]:
    return "stick", FEAT * self.ef.obs_frames

  def _critic_extra_dim(self) -> int:
    return critic_extra_dim(self.stick_cfg)

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    schema = super()._buffer_schema()
    schema["stick_hist"] = FieldSpec(6 * self.stick_cfg.history)
    for k, width in _STATE.items():
      schema[f"stick_{k}"] = FieldSpec(width) if width else FieldSpec()
    schema["stick_obs_hist"] = FieldSpec(
      6 * (self.ef.obs_frames + self.ef.obs_delay_max)
    )
    schema["stick_obs_delay"] = FieldSpec()
    return schema

  def _augment_actor_td(self, actor_td: TensorDict, aux_state: torch.Tensor) -> None:
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    view = obs_view(self.stick_obs, self.ef.obs_frames, self.ef.obs_noise)
    actor_td["stick"] = line_features(view, root_pos, root_quat)

  def _extra_buffer_fields(self) -> dict[str, torch.Tensor]:
    out = {"stick_hist": self.stick["hist"].flatten(1).clone()}
    out.update({f"stick_{k}": self.stick[k].clone() for k in _STATE})
    out["stick_obs_hist"] = self.stick_obs["obs_hist"].flatten(1).clone()
    out["stick_obs_delay"] = self.stick_obs["obs_delay"].clone()
    return out

  def _post_env_step(self, next_obs: TensorDict, dones: torch.Tensor) -> None:
    pelvis = self._pelvis_pos(next_obs["full_state"].to(self.device))
    nxt = stick_step(self.stick_cfg, self.stick, pelvis, self._representation.dt)
    fresh = sample_stick(self.stick_cfg, pelvis)
    reset = dones.to(self.device).bool()
    self.stick = {
      k: torch.where(reset.view(-1, *([1] * (v.dim() - 1))), fresh[k], v)
      for k, v in nxt.items()
    }
    pushed = obs_push(self.stick_obs, self.stick["hist"][:, 0])
    self.stick_obs = obs_reset_where(pushed, self._fresh_obs(), reset)

  def critic_obs_sim(self, rep_state, aux_state, motion_times, sim_ctx) -> torch.Tensor:
    base = super().critic_obs_sim(rep_state, aux_state, motion_times, sim_ctx)
    extra = critic_features(
      self.stick_cfg,
      self.stick,
      aux_state[..., :3],
      aux_state[..., 3:7],
      self._representation.dt,
    )
    return torch.cat([base, extra], dim=-1)

  def _record_safety(self, rep_state, curr_states, motion_times) -> None:
    del rep_state, motion_times
    body = self.corridor_points_full(curr_states)
    hit = (self.obstacle_h(body) > 0).any(-1).float()
    strike = self.obstacle_strike().float()
    v = self.obstacle_speed()
    per_bin = []
    for _, lo, hi in self._bins:
      b = ((v >= lo) & (v < hi)).float()
      per_bin += [b.sum(), (b * hit).sum()]
    self._stick_acc += torch.stack(
      [
        torch.tensor(float(len(hit)), device=self.device),
        hit.sum(),
        strike.sum(),
        (strike * hit).sum(),
        *per_bin,
      ]
    )

  def _sim_stats(self) -> dict[str, torch.Tensor]:
    a = self._stick_acc
    out = {
      "Safety/sim_collision_rate": a[1] / a[0].clamp(min=1),
      "Safety/sim_collision_rate_during_strike": a[3] / a[2].clamp(min=1),
      "Safety/sim_mean_budget": self._budget.mean(),
    }
    for k, (name, _, _) in enumerate(self._bins):
      out[f"Safety/sim_collision_rate_strike_{name}"] = a[5 + 2 * k] / a[
        4 + 2 * k
      ].clamp(min=1)
    self._stick_acc.zero_()
    return out

  def _init_wandb(self, log_dir, name_suffix: str = "") -> None:
    super()._init_wandb(log_dir, name_suffix)
    import json
    from dataclasses import asdict

    import wandb

    wandb.config.update({"ground_stick": asdict(self.stick_cfg)}, allow_val_change=True)
    (log_dir / "ground_stick.json").write_text(
      json.dumps(asdict(self.stick_cfg), indent=2)
    )

  # --- evaluation interface (scripts/eval.py) -------------------------

  @property
  def obstacle_cfg(self) -> GroundStickCfg:
    return self.stick_cfg

  def obstacle_h(self, body: torch.Tensor) -> torch.Tensor:
    """Constraint on the true corridors (no train margin), (B, num_points)."""
    return stick_constraint(
      self.stick_cfg, body, self.stick["hist"][:, 0], self._radii()
    )

  def obstacle_gap(self, body: torch.Tensor) -> torch.Tensor:
    return clearance(self.stick_cfg, body, self.stick["hist"][:, 0], self._radii())

  def obstacle_strike(self) -> torch.Tensor:
    return self.stick["striking"] > 0.5

  def obstacle_speed(self) -> torch.Tensor:
    return self.stick["params"][:, 1]

  def obstacle_draw(
    self, visualizer, idx: int, origin, hit: bool, strike: bool
  ) -> None:
    """A 6 m piece of the stick centred under the pelvis (the rest is off screen)."""
    seg = self.stick["hist"][idx, 0].cpu()
    a, b = seg[:3], seg[3:]
    d = (b - a) / (b - a).norm()
    c = self.stick["center"][idx].cpu()
    mid = a + ((c - a) * d).sum() * d
    mid[2] = a[2]
    color = (
      (0.85, 0.15, 0.15, 0.95)
      if hit
      else ((0.95, 0.55, 0.1, 0.95) if strike else (0.15, 0.45, 0.85, 0.95))
    )
    visualizer.add_cylinder(
      (mid - 3.0 * d).numpy() + origin,
      (mid + 3.0 * d).numpy() + origin,
      self.stick_cfg.stick_radius,
      color,
    )
