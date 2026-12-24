"""A ball thrown at the G1: per-body spherical safety corridors.

The ball is an exogenous, non-physical obstacle. It orbits the (lagged) pelvis
(``orbit_radius``, ``orbit_height``, ``orbit_rate``, at most ``orbit_speed``) and
every ``strike_period`` it is thrown: aimed at the pelvis plus a height offset
(``aim_height``) at launch, it flies straight on at the episode's ``strike_speed``
(log-uniform), so the robot can lean, duck, twist or step out of its line. With
``floor`` it never goes under the ground: a throw that reaches the floor rolls on it.
Heights are offsets from the pelvis; the paper's ball spans the floor to the head.

Each corridor point ``i`` (corridors.py) has a radius ``r_i``:
``h_i = (r_i + r_ball - |p_ball - p_i|) / h_scale`` (clipped below at ``h_floor``);
the safe set is ``{h_i <= 0 for all i}``. In imagination the body positions come
from the world model's predicted state and the ball is rolled out analytically on
top of them.

The actor sees the ball through a motion-capture-like view (observation.py); the
critics get its exact state: position, velocity, the strike clock and the profile.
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
from supersafe.obstacles.corridors import CorridorSpec
from supersafe.obstacles.observation import (
  obs_init,
  obs_push,
  obs_reset_where,
  obs_view,
  points_in_root,
)

CORE_BODIES = ("pelvis", "torso_link")
ROOT = 0  # tracked body 0 is the root (pelvis), the motion anchor
NUM_PARAMS = 5  # orbit radius, orbit height, orbit rate, strike period, strike speed


@dataclass
class BallCfg:
  """The ball; the defaults are the paper's (body ball). Saved as ``ball.json``."""

  ball_radius: float = 0.10
  core_radius: float = 0.16
  """Corridor radius of the pelvis and torso."""
  limb_radius: float = 0.10
  """Corridor radius of every other tracked body."""
  h_scale: float = 0.2
  h_floor: float = -0.25
  history: int = 5
  """Ball positions kept for the critics' features."""
  orbit_radius_min: float = 1.3
  orbit_radius_max: float = 1.6
  orbit_height_min: float = -0.64
  orbit_height_max: float = 0.5
  """Orbit height offset from the pelvis [m], per episode."""
  orbit_rate_min: float = 0.6
  orbit_rate_max: float = 1.6
  orbit_speed: float = 2.0
  strike_period_min: float = 2.5
  strike_period_max: float = 4.0
  strike_duration: float = 0.4
  """Shortest time before the first throw of an episode [s]."""
  strike_speed_min: float = 1.5
  strike_speed_max: float = 4.0
  strike_speed_fixed: float = 0.0
  """> 0: every episode uses this strike speed (evaluation)."""
  follow_tau: float = 0.25
  """Time constant [s] of the orbit centre following the pelvis; 0 = rigidly
  attached. With a lag the robot can gain distance by moving away."""
  aim_height_min: float = -0.64
  aim_height_max: float = 0.5
  """Aim point height offset from the pelvis [m], per throw."""
  floor: bool = True
  """The ball never goes under the ground: its orbit, aim point and flight keep the
  centre at least ``ball_radius`` up, so a throw that reaches the floor rolls on it."""
  strike_exit_dist: float = 1.1
  """A throw ends once the ball has passed the pelvis and is this far from it."""
  strike_max_time: float = 3.0
  train_margin: float = 0.04
  """Constraint tightening [m]: the h the critics and actor learn from (in
  imagination) inflates every corridor by this much; collisions are still
  scored on the true corridors. With it, level 0 certifies this clearance."""

  # Settings of features this release does not have (see humanoid.cfg_from_json).
  RETIRED: ClassVar[dict] = {"strike_mode": "ballistic", "height_ref": "pelvis"}


def strike_bins(cfg: BallCfg) -> list[tuple[str, float, float]]:
  """Strike-speed bins for statistics, matching the configured range."""
  if cfg.strike_speed_min >= 1.0:
    edges = [1.0, 2.0, 3.0, 4.0, float("inf")]
  else:
    edges = [0.0, 1.0, 2.0, 4.0, float("inf")]
  out = []
  for lo, hi in zip(edges[:-1], edges[1:], strict=True):
    name = f"{lo:g}-{hi:g}" if hi != float("inf") else f"{lo:g}+"
    out.append((name, lo, hi))
  return out


def _uniform(n: int, lo: float, hi: float, device) -> torch.Tensor:
  return lo + (hi - lo) * torch.rand(n, device=device)


def sample_ball(cfg: BallCfg, torso_pos: torch.Tensor) -> dict[str, torch.Tensor]:
  """A fresh ball on the orbit around ``torso_pos`` (B, 3), not striking."""
  n, dev = torso_pos.shape[0], torso_pos.device
  sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
  if cfg.strike_speed_fixed > 0:
    v_strike = torch.full((n,), cfg.strike_speed_fixed, device=dev)
  else:
    v_strike = torch.exp(
      _uniform(n, math.log(cfg.strike_speed_min), math.log(cfg.strike_speed_max), dev)
    )
  params = torch.stack(
    [
      _uniform(n, cfg.orbit_radius_min, cfg.orbit_radius_max, dev),
      _uniform(n, cfg.orbit_height_min, cfg.orbit_height_max, dev),
      sign * _uniform(n, cfg.orbit_rate_min, cfg.orbit_rate_max, dev),
      _uniform(n, cfg.strike_period_min, cfg.strike_period_max, dev),
      v_strike,
    ],
    -1,
  )
  theta = _uniform(n, 0.0, 2 * math.pi, dev)
  clock = cfg.strike_duration + torch.rand(n, device=dev) * (
    params[:, 3] - cfg.strike_duration
  )
  pos = _orbit_point(cfg, torso_pos, params, theta)
  hist = pos.unsqueeze(1).repeat(1, cfg.history, 1)
  return {
    "hist": hist,
    "theta": theta,
    "clock": clock,
    "params": params,
    "center": torso_pos.clone(),
    "svel": torch.zeros_like(torso_pos),
    "striking": torch.zeros(n, device=dev),
  }


def _orbit_offset(params: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
  r, z = params[:, 0], params[:, 1]
  return torch.stack([r * torch.cos(theta), r * torch.sin(theta), z], -1)


def _above_floor(cfg: BallCfg, p: torch.Tensor) -> torch.Tensor:
  """``p`` (B, 3) with its height raised to ``ball_radius`` where it is lower."""
  return torch.cat([p[:, :2], p[:, 2:].clamp(min=cfg.ball_radius)], -1)


def _orbit_point(
  cfg: BallCfg, center: torch.Tensor, params: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
  """Orbit position at angle ``theta`` around ``center``."""
  point = center + _orbit_offset(params, theta)
  return _above_floor(cfg, point) if cfg.floor else point


def strike_active(cfg: BallCfg, ball: dict[str, torch.Tensor]) -> torch.Tensor:
  del cfg
  return ball["striking"] > 0.5


def ball_step(
  cfg: BallCfg, ball: dict[str, torch.Tensor], torso_pos: torch.Tensor, dt: float
) -> dict[str, torch.Tensor]:
  """Advance the ball one control step: orbit, then every period a straight throw
  at the torso. Differentiable w.r.t. ``torso_pos`` through the orbit.

  The launch direction is fixed at launch and carries no gradient: the robot
  can only get out of the ball's line, not steer it. After passing, the ball
  rejoins the orbit where it is instead of crossing back through the body.
  """
  params = ball["params"]
  pos = ball["hist"][:, 0]
  if cfg.follow_tau > 0:
    center = ball["center"] + (dt / cfg.follow_tau) * (torso_pos - ball["center"])
  else:
    center = torso_pos
  clock = torch.remainder(ball["clock"] + dt, params[:, 3])
  striking = ball["striking"] > 0.5
  launch = (~striking) & (clock < ball["clock"])
  aim_h = cfg.aim_height_min + (
    cfg.aim_height_max - cfg.aim_height_min
  ) * torch.rand_like(clock)
  aim = torso_pos.detach()
  aim = aim + torch.stack([torch.zeros_like(aim_h), torch.zeros_like(aim_h), aim_h], -1)
  if cfg.floor:
    aim = _above_floor(cfg, aim)
  d = aim - pos.detach()
  dir_ = d / (d.pow(2).sum(-1, keepdim=True) + 1e-8).sqrt()
  svel = torch.where(launch.unsqueeze(-1), params[:, 4:5] * dir_, ball["svel"])
  striking = striking | launch
  rel = pos - torso_pos
  passed = (rel * svel).sum(-1) > 0
  far = (rel.pow(2).sum(-1) + 1e-8).sqrt() > cfg.strike_exit_dist
  end = striking & ((passed & far) | (clock > cfg.strike_max_time))
  striking = striking & ~end
  ang = torch.atan2(pos[:, 1] - center[:, 1], pos[:, 0] - center[:, 0])
  theta = torch.where(end, ang, ball["theta"] + params[:, 2] * dt)
  target = _orbit_point(cfg, center, params, theta)
  delta = target - pos
  dist = (delta.pow(2).sum(-1) + 1e-8).sqrt()
  frac = (cfg.orbit_speed * dt / dist).clamp(max=1.0)
  orbit_pos = pos + delta * frac.unsqueeze(-1)
  new_pos = torch.where(striking.unsqueeze(-1), pos + svel * dt, orbit_pos)
  if cfg.floor:  # roll on the floor
    new_pos = _above_floor(cfg, new_pos)
  return {
    "theta": theta,
    "clock": clock,
    "params": params,
    "center": center,
    "svel": svel,
    "striking": striking.float(),
    "hist": torch.cat([new_pos.unsqueeze(1), ball["hist"][:, :-1]], dim=1),
  }


def corridor_radii(body_names: list[str], cfg: BallCfg, device) -> torch.Tensor:
  return torch.tensor(
    [cfg.core_radius if n in CORE_BODIES else cfg.limb_radius for n in body_names],
    device=device,
  )


def ball_constraint(
  cfg: BallCfg, body_pos_w: torch.Tensor, ball_pos: torch.Tensor, radii: torch.Tensor
) -> torch.Tensor:
  """``h_i`` (B, num_bodies): positive inside body i's corridor."""
  d = ((body_pos_w - ball_pos.unsqueeze(1)).pow(2).sum(-1) + 1e-8).sqrt()
  return ((radii + cfg.ball_radius - d) / cfg.h_scale).clamp(min=cfg.h_floor)


def clearance(
  cfg: BallCfg, body_pos_w: torch.Tensor, ball_pos: torch.Tensor, radii: torch.Tensor
) -> torch.Tensor:
  """Smallest surface gap between the ball and any corridor [m]."""
  d = (body_pos_w - ball_pos.unsqueeze(1)).norm(dim=-1)
  return (d - radii - cfg.ball_radius).amin(-1)


def critic_extra_dim(cfg: BallCfg) -> int:
  return 13 + (3 if cfg.follow_tau > 0 else 0)


def critic_features(
  cfg: BallCfg,
  ball: dict[str, torch.Tensor],
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  dt: float,
) -> torch.Tensor:
  """Privileged ball state for the critics (B, critic_extra_dim(cfg))."""
  hist, params, clock = ball["hist"], ball["params"], ball["clock"]
  pos = quat_apply_inverse(root_quat, hist[:, 0] - root_pos)
  vel = quat_apply_inverse(root_quat, (hist[:, 0] - hist[:, 1]) / dt)
  strike = strike_active(cfg, ball).float()
  to_next = params[:, 3] - clock
  feats = [
    pos,
    vel / 4.0,
    strike.unsqueeze(-1),
    clock.unsqueeze(-1),
    to_next.unsqueeze(-1),
    params[:, 4:5] / 4.0,
    params[:, 0:3],
  ]
  if cfg.follow_tau > 0:
    feats.append(quat_apply_inverse(root_quat, ball["center"] - root_pos))
  return torch.cat(feats, -1)


# Ball state <-> replay buffer, under ``<prefix>_<field>``: field -> width (0 = scalar).
_STATE = {
  "theta": 0,
  "clock": 0,
  "params": NUM_PARAMS,
  "center": 3,
  "svel": 3,
  "striking": 0,
}


def ball_buffer_schema(prefix: str, history: int) -> dict[str, FieldSpec]:
  schema = {f"{prefix}_hist": FieldSpec(3 * history)}
  for k, width in _STATE.items():
    schema[f"{prefix}_{k}"] = FieldSpec(width) if width else FieldSpec()
  return schema


def ball_buffer_fields(
  ball: dict[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor]:
  out = {f"{prefix}_hist": ball["hist"].flatten(1).clone()}
  out.update({f"{prefix}_{k}": ball[k].clone() for k in _STATE})
  return out


def ball_from_batch(
  batch: TensorDict, history: int, prefix: str = "ball"
) -> dict[str, torch.Tensor]:
  out = {"hist": batch[f"{prefix}_hist"].view(-1, history, 3)}
  out.update({k: batch[f"{prefix}_{k}"] for k in _STATE})
  return out


class EFBallWorldModelEnv(EFHumanoidWorldModelEnv):
  """Imagination with the ball: robot from the world model, ball analytic."""

  def __init__(
    self,
    *,
    ball_cfg: BallCfg,
    radii: torch.Tensor,
    spec: CorridorSpec,
    obs_view: tuple[int, float],
    **kwargs: Any,
  ) -> None:
    self.ball_cfg = ball_cfg
    self.radii = radii
    self.spec = spec
    self.obs_frames, self.obs_noise = obs_view
    super().__init__(**kwargs)
    self.ball: dict[str, torch.Tensor] = {}
    self.ball_obs: dict[str, torch.Tensor] = {}

  def reset(self, batch: TensorDict | None = None) -> TensorDict:
    if batch is None:
      batch = self.sample_initial_states()
    self.ball = ball_from_batch(batch, self.ball_cfg.history)
    self.ball_obs = {
      "obs_hist": batch["ball_obs_hist"].unflatten(-1, (-1, 3)),
      "obs_delay": batch["ball_obs_delay"],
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
      self.ball_cfg, self.ball, root_pos, root_quat, self.representation.dt
    )
    return torch.cat([super()._critic_obs(), extra], dim=-1)

  def get_observations(self) -> TensorDict:
    obs = super().get_observations()
    root_pos, root_quat = self.aux_state[..., :3], self.aux_state[..., 3:7]
    view = obs_view(self.ball_obs, self.obs_frames, self.obs_noise)
    obs["ball"] = points_in_root(view, root_pos, root_quat)
    return obs

  def _advance_obstacle(self) -> torch.Tensor:
    body = self._body_pos_w()
    self.ball = ball_step(
      self.ball_cfg, self.ball, body[:, ROOT], self.representation.dt
    )
    self.ball_obs = obs_push(self.ball_obs, self.ball["hist"][:, 0])
    return ball_constraint(
      self.ball_cfg,
      body,
      self.ball["hist"][:, 0],
      self.radii + self.ball_cfg.train_margin,
    )


class EFBallRunner(SuperSafeRunner):
  """``SuperSafeRunner`` with the ball."""

  _wm_env_cls = EFBallWorldModelEnv

  def __init__(self, *args: Any, ball_cfg: BallCfg, **kwargs: Any) -> None:
    self.ball_cfg = ball_cfg
    super().__init__(*args, **kwargs)
    full = self.env.get_observations()["full_state"].to(self.device)
    self.ball = sample_ball(ball_cfg, self._torso_pos(full))
    self.ball_obs = self._fresh_obs()
    # steps, collisions, strike steps, strike collisions; per strike-speed bin:
    # steps and collisions.
    self._bins = strike_bins(ball_cfg)
    self._ball_acc = torch.zeros(4 + 2 * len(self._bins), device=self.device)

  def _body_names(self) -> list[str]:
    return list(self.motion_cmd.cfg.body_names)

  def _radii(self) -> torch.Tensor:
    return self._spec().radii

  def _spec(self) -> CorridorSpec:
    return self._corridor_spec(self.ball_cfg.core_radius, self.ball_cfg.limb_radius)

  def corridor_points_full(self, full: torch.Tensor) -> torch.Tensor:
    """Corridor points (B, P, 3) of simulator full states (eval and statistics)."""
    return self._spec().points(*self._body_frames(full))

  def _fresh_obs(self) -> dict[str, torch.Tensor]:
    ef = self.ef
    return obs_init(self.ball["hist"][:, 0], ef.obs_frames, ef.obs_delay_max)

  def _body_pos(self, full: torch.Tensor) -> torch.Tensor:
    return full[..., : self._representation.num_bodies * 3].unflatten(-1, (-1, 3))

  def _torso_pos(self, full: torch.Tensor) -> torch.Tensor:
    return self._body_pos(full)[:, ROOT]

  # --- hooks ---------------------------------------------------------------

  def _wm_env_kwargs(self) -> dict[str, Any]:
    return {
      "ball_cfg": self.ball_cfg,
      "radii": self._radii(),
      "spec": self._spec(),
      "obs_view": (self.ef.obs_frames, self.ef.obs_noise),
    }

  def _num_constraints(self) -> int:
    return self._spec().num_points

  def _actor_extra(self) -> tuple[str | None, int]:
    return "ball", 3 * self.ef.obs_frames

  def _critic_extra_dim(self) -> int:
    return critic_extra_dim(self.ball_cfg)

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    schema = super()._buffer_schema() | ball_buffer_schema(
      "ball", self.ball_cfg.history
    )
    schema["ball_obs_hist"] = FieldSpec(
      3 * (self.ef.obs_frames + self.ef.obs_delay_max)
    )
    schema["ball_obs_delay"] = FieldSpec()
    return schema

  def _augment_actor_td(self, actor_td: TensorDict, aux_state: torch.Tensor) -> None:
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    view = obs_view(self.ball_obs, self.ef.obs_frames, self.ef.obs_noise)
    actor_td["ball"] = points_in_root(view, root_pos, root_quat)

  def _extra_buffer_fields(self) -> dict[str, torch.Tensor]:
    out = ball_buffer_fields(self.ball, "ball")
    out["ball_obs_hist"] = self.ball_obs["obs_hist"].flatten(1).clone()
    out["ball_obs_delay"] = self.ball_obs["obs_delay"].clone()
    return out

  def _post_env_step(self, next_obs: TensorDict, dones: torch.Tensor) -> None:
    torso = self._torso_pos(next_obs["full_state"].to(self.device))
    nxt = ball_step(self.ball_cfg, self.ball, torso, self._representation.dt)
    fresh = sample_ball(self.ball_cfg, torso)
    reset = dones.to(self.device).bool()
    self.ball = {
      k: torch.where(reset.view(-1, *([1] * (v.dim() - 1))), fresh[k], v)
      for k, v in nxt.items()
    }
    pushed = obs_push(self.ball_obs, self.ball["hist"][:, 0])
    self.ball_obs = obs_reset_where(pushed, self._fresh_obs(), reset)

  def critic_obs_sim(self, rep_state, aux_state, motion_times, sim_ctx) -> torch.Tensor:
    base = super().critic_obs_sim(rep_state, aux_state, motion_times, sim_ctx)
    extra = critic_features(
      self.ball_cfg,
      self.ball,
      aux_state[..., :3],
      aux_state[..., 3:7],
      self._representation.dt,
    )
    return torch.cat([base, extra], dim=-1)

  def _record_safety(self, rep_state, curr_states, motion_times) -> None:
    del rep_state, motion_times
    body = self.corridor_points_full(curr_states)
    hit = (
      ball_constraint(self.ball_cfg, body, self.ball["hist"][:, 0], self._radii()) > 0
    )
    hit = hit.any(-1).float()
    strike = strike_active(self.ball_cfg, self.ball).float()
    v = self.ball["params"][:, 4]
    per_bin = []
    for _, lo, hi in self._bins:
      b = ((v >= lo) & (v < hi)).float()
      per_bin += [b.sum(), (b * hit).sum()]
    self._ball_acc += torch.stack(
      [
        torch.tensor(float(len(hit)), device=self.device),
        hit.sum(),
        strike.sum(),
        (strike * hit).sum(),
        *per_bin,
      ]
    )

  def _sim_stats(self) -> dict[str, torch.Tensor]:
    a = self._ball_acc
    out = {
      "Safety/sim_collision_rate": a[1] / a[0].clamp(min=1),
      "Safety/sim_collision_rate_during_strike": a[3] / a[2].clamp(min=1),
      "Safety/sim_mean_budget": self._budget.mean(),
    }
    for k, (name, _, _) in enumerate(self._bins):
      out[f"Safety/sim_collision_rate_strike_{name}"] = a[5 + 2 * k] / a[
        4 + 2 * k
      ].clamp(min=1)
    self._ball_acc.zero_()
    return out

  def _init_wandb(self, log_dir, name_suffix: str = "") -> None:
    super()._init_wandb(log_dir, name_suffix)
    import json
    from dataclasses import asdict

    import wandb

    wandb.config.update({"ball": asdict(self.ball_cfg)}, allow_val_change=True)
    (log_dir / "ball.json").write_text(json.dumps(asdict(self.ball_cfg), indent=2))

  # --- evaluation interface (scripts/eval.py) -------------------------

  obstacle_name = "ball"

  @property
  def obstacle_cfg(self) -> BallCfg:
    return self.ball_cfg

  def obstacle_h(self, body: torch.Tensor) -> torch.Tensor:
    """Constraint on the true corridors (no train margin), (B, num_bodies)."""
    return ball_constraint(self.ball_cfg, body, self.ball["hist"][:, 0], self._radii())

  def obstacle_gap(self, body: torch.Tensor) -> torch.Tensor:
    return clearance(self.ball_cfg, body, self.ball["hist"][:, 0], self._radii())

  def obstacle_strike(self) -> torch.Tensor:
    return strike_active(self.ball_cfg, self.ball)

  def obstacle_speed(self) -> torch.Tensor:
    return self.ball["params"][:, 4]

  def obstacle_draw(
    self, visualizer, idx: int, origin, hit: bool, strike: bool
  ) -> None:
    color = (
      (0.85, 0.15, 0.15, 0.95)
      if hit
      else ((0.95, 0.55, 0.1, 0.95) if strike else (0.15, 0.45, 0.85, 0.95))
    )
    center = self.ball["hist"][idx, 0].cpu().numpy()
    visualizer.add_sphere(center + origin, self.ball_cfg.ball_radius, color)
