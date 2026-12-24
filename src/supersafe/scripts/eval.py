"""Evaluate or record a SuperSafe policy (``--ef-dir``, ball or ground stick).

Modes:
  video  one env per clip (``--clips``), reference ghost, obstacle and per-body
         collision spheres, overlay of the budget and the closest gap.
  stats  ``--num-envs`` envs sampled uniformly over all clips; dodge rate, tracking
         errors, falls. ``--supermimic-protocol`` is the paper's tracking benchmark;
         ``--safeset`` also records what the safe-set tables need.

Budget: ``--budget zstar`` (z*(x) re-solved every step from the critics),
``student`` (the distilled z(o, level)) or a constant.

Deterministic actor, frozen normalizers, no push events unless ``--keep-push``.
The DR events are kept so the sim-context normalization matches training.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import time
from pathlib import Path

import mjlab.tasks  # noqa: F401
import mujoco
import numpy as np
import supermimic.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from supermimic.scripts.train_utils import setup_device

from supersafe.config import (
  DEFAULT_CFG_FILE,
  EFHumanoidCfg,
  cfg_from_json,
  fetch_run_config,
  load_runner_cfg,
)
from supersafe.epigraph.rootfind import solve_epigraph_z_star, solve_z_star
from supersafe.inner.start_point import apply_global_pos_target, track_start_frames
from supersafe.obstacles.ball import strike_bins
from supersafe.solver import INNER_SOLVERS, TASK, load_scenario_cfg

DEFAULT_CLIPS = (
  "lafan_sprint1_subject2,lafan_run2_subject4,lafan_fight1_subject2,"
  "lafan_dance2_subject1,lafan_walk1_subject1"
)


def parse() -> argparse.Namespace:
  ap = argparse.ArgumentParser()
  ap.add_argument("--label", required=True)
  ap.add_argument("--ef-dir", required=True, help="SuperSafe run directory")
  ap.add_argument(
    "--budget",
    default="zstar",
    help="'zstar' (privileged root-finding on the epigraph value), 'zstar_h' (safety only: "
    "smallest z with max_i Vh_i(x, z) <= level, EFPPO's Rootfinder), 'student' "
    "(observation-only z(o, level)), or a constant budget",
  )
  ap.add_argument(
    "--student", default=None, help="student checkpoint (default: <ef-dir>/zstudent.pt)"
  )
  ap.add_argument(
    "--fallback",
    choices=["argmin", "zmax"],
    default="argmin",
    help="budget where no z is feasible: least violation (argmin) or z_max (EFPPO)",
  )
  ap.add_argument(
    "--level", type=float, default=None, help="default: the run's safe_level"
  )
  ap.add_argument("--mode", choices=["video", "stats"], default="video")
  ap.add_argument("--clips", default=DEFAULT_CLIPS)
  ap.add_argument("--frames", type=int, default=500)
  ap.add_argument(
    "--offset",
    type=int,
    default=1000,
    help="video: start frame within each clip (clamped to the clip)",
  )
  ap.add_argument("--keep-push", action="store_true", help="keep push events")
  ap.add_argument(
    "--supermimic-protocol",
    action="store_true",
    help="stats: SuperMimic's tracking benchmark (benchmark_reward.py): no push events, the "
    "sim-context randomisation zeroed (foot friction 1, base CoM 0, encoder bias 0), no reset "
    "perturbation (pose, velocity, joint position), no time-out; env i plays clip i mod "
    "n_clips once from its first frame to its end (--steps: the longest clip, unless larger). "
    "Steps after an env's first play are left out of every statistic; adds the per-play "
    "completion (motion_end) and failure (fall) counts. The obstacle strikes as usual.",
  )
  ap.add_argument(
    "--strike-speed",
    type=float,
    default=0.0,
    help="fixed strike speed [m/s] (0 = training distribution)",
  )
  ap.add_argument(
    "--ball-cfg",
    default=None,
    help="evaluate on this ball.json / ground_stick.json instead of the run's own",
  )
  ap.add_argument(
    "--hold-strike",
    action="store_true",
    help="hold the obstacle's strike clock at 0.5 s every step, so it keeps "
    "orbiting / waiting and never launches while every critic input stays in the training range "
    "(--no-strike sets a 1e9 s period, which the critic's time-to-next-strike input has never seen)",
  )
  ap.add_argument(
    "--no-strike",
    action="store_true",
    help="the obstacle waits / orbits and never strikes (drift eval)",
  )
  ap.add_argument("--num-envs", type=int, default=1024)
  ap.add_argument(
    "--pin-start",
    type=int,
    default=None,
    help="stats: every episode starts at this motion frame (e.g. 0 on a static single-pose clip, "
    "for drift-while-standing tests); also saves the per-step series",
  )
  ap.add_argument(
    "--displace",
    default="",
    help="out-of-bound recovery test (stats): comma list of distances [m]; the envs are split evenly "
    "over them and each env's FIRST episode starts with the robot moved that far from the start, "
    "random direction (reference, start, limit centre unchanged; the start input keeps the true "
    "start plus the training offset). Episodes do not time out; saves the per-step series",
  )
  ap.add_argument("--displace-seed", type=int, default=0)
  ap.add_argument(
    "--safeset",
    action="store_true",
    help="stats: safe-set check. Every step also root-finds the safety-only set "
    "S = {x : min_z max_i Vh_i(x, z) <= level} and records per-step membership, the true "
    "constraint, strikes, resets and push events in <label>_safeset.npz",
  )
  ap.add_argument("--steps", type=int, default=1000)
  ap.add_argument("--registry-file", required=True)
  ap.add_argument("--motion-dir", required=True)
  ap.add_argument(
    "--cfg-file",
    default=str(DEFAULT_CFG_FILE),
    help="reference run config (JSON with env_cfg and runner_cfg)",
  )
  ap.add_argument(
    "--cfg-run",
    default=None,
    help="take the reference run config from this W&B run instead",
  )
  ap.add_argument("--out-dir", required=True)
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--seed", type=int, default=7)
  ap.add_argument(
    "--ghost-align",
    choices=["none", "xy_yaw", "full"],
    default="none",
    help="video: draw the reference ghost at the robot's root; xy_yaw keeps the "
    "reference height and tilt (as the tracking reward's anchor alignment), full "
    "copies the robot's root pose so only joint angles differ",
  )
  ap.add_argument(
    "--cam-fit",
    action="store_true",
    help="video: the main camera looks at the middle of the robot, the reference ghost and the episode "
    "start and backs off so all three stay in frame (with --ghost-align none the ghost can be metres away)",
  )
  ap.add_argument(
    "--views",
    default="main",
    help="video: comma list of camera views side by side: main (default camera), "
    "top (from above), side (main turned 90 deg, near level)",
  )
  ap.add_argument(
    "--start-marker",
    type=float,
    default=0.0,
    help="video: > 0 marks the episode's start on the ground (green disk) with a ring of this "
    "radius [m] and prints the distance from it (drift videos)",
  )
  ap.add_argument(
    "--trail",
    type=int,
    default=0,
    help="video: draw the obstacle's last N positions during a strike",
  )
  ap.add_argument(
    "--body-spheres",
    choices=["all", "hit"],
    default="all",
    help="video: draw every body's corridor sphere, or only the ones being hit",
  )
  ap.add_argument(
    "--ghost-rgba", default="", help="video: reference ghost colour r,g,b,a"
  )
  return ap.parse_args()


def _obstacle_xy(runner, robot_xy: torch.Tensor) -> torch.Tensor | None:
  """Obstacle xy nearest the robot (env-local): the ball centre, or the closest
  point of the stick segment; None for scenarios without one."""
  ball = getattr(runner, "ball", None)
  if isinstance(ball, dict) and "hist" in ball:
    return ball["hist"][:, 0, :2]
  stick = getattr(runner, "stick", None)
  if isinstance(stick, dict) and "hist" in stick and stick["hist"].shape[-1] == 6:
    a, b = stick["hist"][:, 0, 0:2], stick["hist"][:, 0, 3:5]
    d = b - a
    s = ((robot_xy - a) * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-9)
    return a + s.clamp(0.0, 1.0).unsqueeze(-1) * d
  return None


def _no_strike(scen_cfg, args) -> None:
  """--no-strike: the obstacle waits / orbits for the whole run and never strikes
  (strike period far beyond the run), for the drift-without-attack evaluation."""
  if getattr(args, "no_strike", False):
    scen_cfg.strike_period_min = scen_cfg.strike_period_max = 1.0e9


PUSHED: dict[str, torch.Tensor] = {}
"""``PUSHED["mask"]`` (num_envs,) bool: envs a push event hit since the last clear."""


def _flag_pushes(func):
  """Wrap a push event term so the envs it hits are flagged in ``PUSHED["mask"]``."""

  def pushed(env, env_ids, *a, **kw):
    mask = PUSHED.get("mask")
    if mask is None or mask.shape[0] != env.num_envs:
      mask = PUSHED["mask"] = torch.zeros(
        env.num_envs, dtype=torch.bool, device=env.device
      )
    if env_ids is None:
      mask[:] = True
    else:
      mask[env_ids] = True
    return func(env, env_ids, *a, **kw)

  return pushed


def displace_robots(args, env, runner, mc, n, device) -> dict:
  """--displace: move each env's robot ``D`` metres from its start in a random direction, right
  after the reset. The reference, the start (reward target, limit centre) stay put; for
  origin_obs runs the start input is drawn first, from the robot at the start (the true start plus
  the training offset), so it keeps pointing at the start after the move."""
  uenv = env.unwrapped
  dists = torch.tensor([float(v) for v in args.displace.split(",")], device=device)
  g = torch.Generator(device="cpu").manual_seed(args.displace_seed)
  D = dists[
    (torch.arange(n) * len(dists) // n).to(device)
  ]  # contiguous blocks, one per distance
  theta = (torch.rand(n, generator=g) * 2 * torch.pi).to(device)
  aux_before = runner._representation.extract_aux_state(
    env.get_observations()["full_state"].to(device)
  )
  if hasattr(runner, "_origin_xy") and getattr(runner.ef, "origin_obs", 0):
    runner._origin_xy = runner._fresh_origin(aux_before)
  robot = uenv.scene["robot"]
  pose = robot.data.root_link_pose_w.clone()
  start_w = mc._ef_start_xy + uenv.scene.env_origins[:, :2]
  shift = torch.stack([D * torch.cos(theta), D * torch.sin(theta)], -1)
  pose[:, :2] = pose[:, :2] + shift
  state = torch.cat([pose, torch.zeros(n, 6, device=device)], -1)
  robot.write_root_state_to_sim(state)
  uenv.sim.forward()
  uenv.observation_manager._obs_buffer = (
    None  # get_observations() caches the step's obs: recompute
  )
  runner._seed_sim_history()
  # bearing of the start seen from the robot (0 = straight ahead, +pi/2 = to its left)
  q = robot.data.root_link_pose_w[:, 3:7]
  yaw = torch.atan2(
    2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)
  )
  to_start = start_w - robot.data.root_link_pose_w[:, :2]
  bearing = (
    torch.remainder(
      torch.atan2(to_start[:, 1], to_start[:, 0]) - yaw + torch.pi, 2 * torch.pi
    )
    - torch.pi
  )
  d0 = (mc.robot_anchor_pos_w[:, :2] - start_w).norm(dim=-1)
  if (
    getattr(runner, "_origin_xy", None) is not None
  ):  # the start input, checked in the aux frame
    aux = runner._representation.extract_aux_state(
      env.get_observations()["full_state"].to(device)
    )
    off = aux[:, :2] - robot.data.root_link_pose_w[:, :2]  # aux frame minus world frame
    o_err = (runner._origin_xy - (start_w + off)).norm(dim=-1)
    o_rob = (runner._origin_xy - aux[:, :2]).norm(dim=-1)
    moved = (aux[:, :2] - aux_before[:, :2]).norm(dim=-1)
    print(
      f"[displace] full_state root moved per block {[round(float(moved[D == d].mean()), 2) for d in dists]}",
      flush=True,
    )
    print(
      f"[displace] start input: |input - true start| max {float(o_err.max()):.3f} m (<= 0.5 by design); "
      f"|input - robot| per block {[round(float(o_rob[D == d].mean()), 2) for d in dists]}",
      flush=True,
    )
  print(
    f"[displace] distances {dists.tolist()}, {n // len(dists)} envs each; "
    f"measured |robot - start| per block: "
    f"{[round(float(d0[D == d].mean()), 3) for d in dists]}",
    flush=True,
  )
  return {"D": D, "theta": theta, "bearing": bearing, "d0": d0}


def build(args, device):
  cfg = load_runner_cfg(
    fetch_run_config(getattr(args, "cfg_run", None), getattr(args, "cfg_file", None))
  )
  cfg.wandb_run_path = None
  over = Path(args.ef_dir) / "runner.json"
  solver_name = "supermimic"
  if over.exists():  # inner solver and actor input the run was trained with
    saved = json.loads(over.read_text())
    solver_name = saved.pop("inner_solver", solver_name)
    for k, v in saved.items():
      setattr(cfg, k, v)
    print(f"[INFO] runner overrides from {over}: {json.loads(over.read_text())}")
  cfg.sampling_mode = "uniform"
  cfg.policy.noise = 0.0
  cfg.policy.batch_size = 256
  cfg.buffer_size = 8
  names = [
    n.strip().split("/")[-1].split(":")[0]
    for n in Path(args.registry_file).read_text().strip().split(",")
  ]
  env_cfg = load_env_cfg(TASK, play=False)
  env_cfg.seed = args.seed
  ef = cfg_from_json(EFHumanoidCfg, Path(args.ef_dir) / "efppo.json")
  apply_global_pos_target(env_cfg, ef.global_pos_target, ef.global_pos_std)
  keys = [k for k in (ef.emphasize_clips or "").split(",") if k]
  if ef.emphasize_share > 0 and keys and not any(k in n for k in keys for n in names):
    # Reset-sampling emphasis from training; meaningless for clips outside the training set.
    print(f"[eval] no clip matches emphasize_clips={keys}: emphasis off")
    ef = dataclasses.replace(ef, emphasize_share=0.0)
  mc_cfg = env_cfg.commands["motion"]
  mc_cfg.motion_file = [str(Path(args.motion_dir) / f"{n}.npz") for n in names]
  mc_cfg.sampling_mode = "uniform"
  if not args.keep_push:
    for k in [k for k in env_cfg.events if "push" in k]:
      env_cfg.events.pop(k)
  else:
    for k in [k for k in env_cfg.events if "push" in k]:
      env_cfg.events[k].func = _flag_pushes(env_cfg.events[k].func)
  if getattr(args, "supermimic_protocol", False):
    assert args.mode == "stats", "--supermimic-protocol is a stats protocol"
    for k in [k for k in env_cfg.events if "push" in k]:
      env_cfg.events.pop(k)
    # SuperMimic's benchmark_reward._configure_env: the sim-context events stay (the
    # sim-context input keeps its layout) with their randomisation zeroed.
    if "foot_friction" in env_cfg.events:
      env_cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    if "base_com" in env_cfg.events:
      env_cfg.events["base_com"].params["ranges"] = {i: (0.0, 0.0) for i in range(3)}
    if "encoder_bias" in env_cfg.events:
      env_cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    mc_cfg.pose_range = {}
    mc_cfg.velocity_range = {}
    mc_cfg.joint_position_range = (0.0, 0.0)
    if "actor" in env_cfg.observations:
      env_cfg.observations["actor"].enable_corruption = False
    env_cfg.episode_length_s = (
      1.0e5  # no time-out: an episode ends at the clip end or a fall
    )
  video = args.mode == "video"
  if video:
    clips = args.clips.split(",")
    mc_cfg.pose_range = {}
    mc_cfg.velocity_range = {}
    mc_cfg.joint_position_range = (0.0, 0.0)
    mc_cfg.debug_vis = True
    mc_cfg.viz.mode = "ghost"
    env_cfg.scene.num_envs = len(clips)
    env_cfg.episode_length_s = 1.0e4
    env_cfg.viewer.height, env_cfg.viewer.width = args.height, args.width
    env_cfg.viewer.max_extra_envs = 0
    if args.ghost_rgba:
      mc_cfg.viz.ghost_color = tuple(float(x) for x in args.ghost_rgba.split(","))
  else:
    clips = []
    env_cfg.scene.num_envs = args.num_envs
    if getattr(args, "pin_start", None) is not None or getattr(args, "displace", ""):
      env_cfg.episode_length_s = 1.0e4  # standing-drift test: no time-out resets
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(
      cfg=env_cfg, device=device, render_mode="rgb_array" if video else None
    )
  )

  scen = load_scenario_cfg(args.ef_dir, args.ball_cfg)
  scen.strike_speed_fixed = args.strike_speed
  _no_strike(scen, args)
  solver = INNER_SOLVERS[solver_name](env, cfg, ef, scen, device=device)
  solver.load(args.ef_dir)
  solver.critic.eval()
  solver.actor.eval()
  runner = solver.runner
  runner._flush_normalization = lambda: runner._pending_norm_updates.clear()
  return env, runner, ef, names, clips


def pick_windows(mc, names, clips, frames, offset, device):
  """Start frame per clip: ``offset`` frames into the clip, clamped so that the
  window of ``frames`` fits."""
  ends = mc.motion.motion_ends
  starts = torch.cat([torch.zeros(1, dtype=torch.long, device=ends.device), ends[:-1]])
  out, clip_starts = [], []
  for c in clips:
    i = names.index(c)
    s, e = int(starts[i]), int(ends[i])
    clip_starts.append(s)
    out.append(s + max(0, min(offset, e - s - frames - 2)))
  return torch.tensor(out, device=device), clip_starts


def root_speeds(
  rep_state: torch.Tensor, num_bodies: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Root (body 0) linear and angular speed of maxcoord representation states."""
  v = rep_state[..., 9 * num_bodies : 9 * num_bodies + 3]
  w = rep_state[..., 12 * num_bodies : 12 * num_bodies + 3]
  return (v.pow(2).sum(-1) + 1e-8).sqrt(), (w.pow(2).sum(-1) + 1e-8).sqrt()


def overlay(
  img: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]
) -> np.ndarray:
  from PIL import Image, ImageDraw, ImageFont

  im = Image.fromarray(img)
  draw = ImageDraw.Draw(im, "RGBA")
  font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
  draw.rectangle([6, 6, 330, 10 + 20 * len(lines)], fill=(255, 255, 255, 200))
  for k, (text, color) in enumerate(lines):
    draw.text((12, 9 + 20 * k), text, fill=color, font=font)
  return np.asarray(im)


def write_mp4(path: Path, imgs: list[np.ndarray], fps: int) -> None:
  h, w = imgs[0].shape[:2]
  p = subprocess.Popen(
    [
      "ffmpeg",
      "-y",
      "-loglevel",
      "error",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      f"{w}x{h}",
      "-r",
      str(fps),
      "-i",
      "-",
      "-c:v",
      "libx264",
      "-crf",
      "24",
      "-preset",
      "medium",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      str(path),
    ],
    stdin=subprocess.PIPE,
  )
  assert p.stdin is not None
  for f in imgs:
    p.stdin.write(np.ascontiguousarray(f).tobytes())
  p.stdin.close()
  p.wait()


def _record_obstacle(
  extra: dict, t: int, T: int, runner, full: torch.Tensor, h: torch.Tensor
) -> None:
  """--safeset extras at step t: the constraint of every corridor point (hb), and the
  obstacle's reference point and velocity relative to the robot's root in its yaw
  frame (orel, ovel; x forward, y left, z up), plus the point's world height (oz).
  Ball: its centre and launch velocity (zero while orbiting). Stick: its midpoint and
  sweep velocity (direction psi, speed)."""
  n = h.shape[0]
  if not extra:
    dev = h.device
    extra["hb"] = torch.zeros(T, n, h.shape[-1], dtype=torch.float16, device=dev)
    for k in ("orel", "ovel"):
      extra[k] = torch.zeros(T, n, 3, dtype=torch.float16, device=dev)
    extra["oz"] = torch.zeros(T, n, dtype=torch.float16, device=dev)
  pos, rot = runner._body_frames(full)
  root, R = pos[:, 0], rot[:, 0]
  yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
  c, s = torch.cos(yaw), torch.sin(yaw)
  if hasattr(runner, "ball"):
    p = runner.ball["hist"][:, 0]
    v = runner.ball.get("svel", torch.zeros_like(p))
  else:
    seg = runner.stick["hist"][:, 0]
    p = 0.5 * (seg[:, :3] + seg[:, 3:6])
    psi = runner.stick.get("psi", torch.zeros_like(p[:, 0]))
    spd = runner.obstacle_speed()
    v = torch.stack(
      [spd * torch.cos(psi), spd * torch.sin(psi), torch.zeros_like(spd)], -1
    )

  def yawed(x: torch.Tensor) -> torch.Tensor:
    return torch.stack(
      [c * x[:, 0] + s * x[:, 1], -s * x[:, 0] + c * x[:, 1], x[:, 2]], -1
    )

  extra["hb"][t] = h.half()
  extra["orel"][t] = yawed(p - root).half()
  extra["ovel"][t] = yawed(v).half()
  extra["oz"][t] = p[:, 2].half()


def align_ghost(mc, mode: str) -> None:
  """Replace the motion command's ghost drawing with a root-aligned one.

  The stock ghost sits at the reference root in the world, so drift and side
  steps separate it from the robot. Here the reference pose is moved onto the
  robot's root (pelvis = anchor): ``xy_yaw`` takes the robot's xy and heading
  and keeps the reference height, roll and pitch; ``full`` takes the robot's
  whole root pose. Joint angles always come from the reference.
  """
  import copy
  import types

  from mjlab.utils.lab_api.math import quat_inv, quat_mul, yaw_quat

  assert mc.cfg.body_names[0] == mc.cfg.anchor_body_name, "root must be the anchor"

  def vis(self, visualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    if self._ghost_model is None:
      self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
      for gi in range(self._ghost_model.ngeom):
        if (
          self._ghost_model.geom_contype[gi] != 0
          or self._ghost_model.geom_conaffinity[gi] != 0
        ):
          self._ghost_model.geom_rgba[gi, 3] = 0
        else:
          self._ghost_model.geom_rgba[gi] = self._ghost_color
    rp, rq = self.robot_anchor_pos_w, self.robot_anchor_quat_w
    if mode == "full":
      pos, quat = rp, rq
    else:
      ap, aq = self.anchor_pos_w, self.anchor_quat_w
      pos = torch.cat([rp[:, :2], ap[:, 2:3]], dim=-1)
      quat = quat_mul(yaw_quat(quat_mul(rq, quat_inv(aq))), aq)
    idx = self._env.scene[self.cfg.entity_name].indexing
    fq, jq = idx.free_joint_q_adr.cpu().numpy(), idx.joint_q_adr.cpu().numpy()
    for b in env_indices:
      qpos = np.zeros(self._env.sim.mj_model.nq)
      qpos[fq[0:3]] = pos[b].cpu().numpy()
      qpos[fq[3:7]] = quat[b].cpu().numpy()
      qpos[jq] = self.joint_pos[b].cpu().numpy()
      visualizer.add_ghost_entity(qpos, model=self._ghost_model, label=f"ghost_{b}")

  mc._debug_vis_impl = types.MethodType(vis, mc)


def main() -> None:
  args = parse()
  device = setup_device(None)
  env, runner, ef, names, clips = build(args, device)
  uenv = env.unwrapped
  mc, tm, rm = runner.motion_cmd, uenv.termination_manager, uenv.reward_manager
  if args.mode == "video" and args.ghost_align != "none":
    align_ghost(mc, args.ghost_align)
  rep, motion = runner._representation, runner.motion
  level = args.level if args.level is not None else ef.safe_level
  video = args.mode == "video"
  n = env.num_envs
  T = args.frames if video else args.steps
  sm = getattr(args, "supermimic_protocol", False)
  if sm:  # every env plays its clip once from the first frame: run as long as the longest clip
    sm_ends = mc.motion.motion_ends.to(device)
    sm_starts = torch.cat([sm_ends.new_zeros(1), sm_ends[:-1]])
    T = max(T, int((sm_ends - sm_starts).max()) + 2)
    print(f"[eval] SuperMimic protocol: {len(sm_ends)} clips, {T} steps")
  dt = uenv.step_dt
  stick = runner.obstacle_name == "ground_stick"
  cur: dict = {}
  if video:
    radii_np = runner._radii().cpu().numpy()
    # full_state positions are relative to each env's origin; the renderer is not.
    origins = uenv.scene.env_origins.cpu().numpy()
    orig_update = uenv.update_visualizers

    def update_visualizers(visualizer):
      orig_update(visualizer)
      for idx in visualizer.get_env_indices(n):
        hit = cur["h"][idx] > 0
        runner.obstacle_draw(
          visualizer, idx, origins[idx], bool(hit.any()), bool(cur["strike"][idx])
        )
        if args.trail:
          draw_trail(visualizer, idx)
        if args.start_marker > 0:
          sx, sy = start_np()[idx]
          visualizer.add_cylinder(
            np.array([sx, sy, 0.0]),
            np.array([sx, sy, 0.012]),
            0.10,
            (0.15, 0.7, 0.3, 0.9),
          )
          for k in range(36):
            ang = 2 * np.pi * k / 36
            q = np.array(
              [
                sx + args.start_marker * np.cos(ang),
                sy + args.start_marker * np.sin(ang),
                0.01,
              ]
            )
            visualizer.add_sphere(q, 0.025, (0.15, 0.7, 0.3, 0.8))
        for j, p in enumerate(cur["body"][idx]):
          if args.body_spheres == "hit" and not hit[j]:
            continue
          c = (0.9, 0.2, 0.2, 0.30) if hit[j] else (0.35, 0.65, 0.95, 0.10)
          visualizer.add_sphere(p + origins[idx], float(radii_np[j]), c)

    def start_np():  # the episode's start xy in world coordinates (the renderer's frame)
      return (mc._ef_start_xy + uenv.scene.env_origins[:, :2]).cpu().numpy()

    uenv.update_visualizers = update_visualizers
    trails: list[list] = [[] for _ in range(n)]

    def obstacle_geoms(idx):
      if stick:
        seg = runner.stick["hist"][idx, 0].cpu().numpy()
        return [("cyl", seg[:3].copy(), seg[3:].copy(), runner.stick_cfg.stick_radius)]
      return [
        (
          "sph",
          runner.ball["hist"][idx, 0].cpu().numpy().copy(),
          runner.ball_cfg.ball_radius,
        )
      ]

    def draw_trail(visualizer, idx):
      k = len(trails[idx])
      for j, geoms in enumerate(trails[idx][:-1]):
        a = 0.08 + 0.32 * (j + 1) / max(k, 1)
        for g in geoms:
          if g[0] == "cyl":
            visualizer.add_cylinder(
              g[1] + origins[idx], g[2] + origins[idx], 0.5 * g[3], (0.95, 0.55, 0.1, a)
            )
          else:
            visualizer.add_sphere(g[1] + origins[idx], 0.5 * g[2], (0.95, 0.55, 0.1, a))

  if video:
    start_frames, clip_starts = pick_windows(
      mc, names, clips, args.frames, args.offset, device
    )

    def pinned(
      env_ids,
    ):  # the reset frames; MotionCommand writes them via set_time_steps
      ids = torch.arange(n, device=device)[slice(None) if env_ids is None else env_ids]
      return start_frames[ids]

    mc._uniform_sampling = pinned
  elif args.pin_start is not None:
    mc._uniform_sampling = lambda env_ids: torch.full(
      (n if env_ids is None else len(torch.arange(n, device=device)[env_ids]),),
      args.pin_start,
      device=device,
      dtype=torch.long,
    )
  elif (
    args.displace
  ):  # moving clips: start frames that leave a whole test window before the clip end
    d_ends = mc.motion.motion_ends.to(device)
    d_starts = torch.cat([d_ends.new_zeros(1), d_ends[:-1]])
    room = (d_ends - d_starts - args.steps - 50).clamp(min=1)
    g = torch.Generator(device="cpu").manual_seed(args.displace_seed + 1)
    d_clip = (torch.arange(n) % len(d_ends)).to(device)
    d_frame = (
      d_starts[d_clip] + (torch.rand(n, generator=g).to(device) * room[d_clip]).long()
    )

    def displace_frames(env_ids):
      ids = torch.arange(n, device=device)[slice(None) if env_ids is None else env_ids]
      return d_frame[ids]

    mc._uniform_sampling = displace_frames
  elif (
    sm
  ):  # SuperMimic's benchmark: env i plays clip i mod n_clips from its first frame
    sm_frame = sm_starts[torch.arange(n, device=device) % len(sm_ends)]

    def clip_start_frames(env_ids):
      ids = torch.arange(n, device=device)[slice(None) if env_ids is None else env_ids]
      return sm_frame[ids]

    mc._uniform_sampling = clip_start_frames
  track_start_frames(
    mc
  )  # the episode's first clip frame (the in-place reward's xy target)
  env.reset()
  runner._seed_sim_history()
  disp = displace_robots(args, env, runner, mc, n, device) if args.displace else None

  keys = [
    "v",
    "w",
    "ref_v",
    "ref_w",
    "z",
    "margin",
    "vl",
    "vh",
    "err_body_pos",
    "err_anchor_pos",
    "err_anchor_xy_start",
    "err_anchor_xy_clip",
    "hspeed",
    "away",
    "reward",
    "fall",
    "done",
    "gap",
    "hit",
    "strike",
    "vstrike",
    "strike_end",
    "strike_ok",
    "strike_gap",
    "strike_vh0",
    "strike_z0",
    "clip",
    "foot_lo",
    "foot_hi",
    "strike_foot_lo",
    "strike_foot_hi",
    "hit_z",
    "hit_pt",
    "obs_x",
    "obs_y",
    "obs_z",  # ball centre (env frame)
    "pt_x",
    "pt_y",
    "pt_z",  # the most violated corridor point (env frame)
    "minvh",
    "feas_epi",
    "hmax",
    "push",
  ]
  rec = {k: torch.zeros(T, n, device=device) for k in keys}
  extra: dict[
    str, torch.Tensor
  ] = {}  # --safeset: per-corridor h and obstacle kinematics
  frames: list = [[] for _ in range(n)] if video else []
  t0 = time.time()
  # Per-strike tally: a strike is dodged if no corridor is touched from launch to
  # its end; a fall during a strike counts as a failure, a motion-end reset is dropped.
  motion_ends = mc.motion.motion_ends.to(device)
  student = None
  if args.budget == "student":
    from supersafe.epigraph.networks import ZStudent

    ck = torch.load(
      args.student or Path(args.ef_dir) / "zstudent.pt", map_location=device
    )
    student = ZStudent(ck["in_dim"], tuple(ck["hidden"]), ck["z_min"], ck["z_max"])
    student.load_state_dict(ck["state_dict"])
    student.to(device).eval()
    print(
      f"[INFO] student budget z(o, level={level}), trained on levels {ck['levels']}"
    )
  prev_active = torch.zeros(n, dtype=torch.bool, device=device)
  prev_xy: torch.Tensor | None = None
  acc_hit = torch.zeros(n, dtype=torch.bool, device=device)
  n_strikes = torch.zeros(n, device=device)
  n_dodged = torch.zeros(n, device=device)
  # Per sweep (stick): the highest the lower and the higher ankle got during it
  # (both feet up = a jump; one = a lifted foot).
  ankles = [i for i, b in enumerate(mc.cfg.body_names) if "ankle" in b]
  acc_foot_lo = torch.zeros(n, device=device)
  acc_foot_hi = torch.zeros(n, device=device)
  acc_gap = torch.full((n,), 9.0, device=device)  # closest gap during the strike
  vh0 = torch.zeros(n, device=device)  # Vh(x, z) and z at launch
  z0 = torch.zeros(n, device=device)

  views = args.views.split(",")

  fit_state: dict = {}

  def fit_camera(cam, i):
    """--cam-fit: free camera on the middle of robot / ghost / start, distance grows with their spread."""
    pts = [mc.robot_anchor_pos_w[i, :2], mc.anchor_pos_w[i, :2]]
    if hasattr(mc, "_ef_start_xy"):
      pts.append(mc._ef_start_xy[i] + uenv.scene.env_origins[i, :2])
    p = torch.stack(pts).cpu().numpy()
    lo, hi = p.min(0), p.max(0)
    span = float(np.linalg.norm(hi - lo))
    want = np.array([*(0.5 * (lo + hi)), 0.75, max(fit_state["d0"], 0.95 * span + 1.8)])
    prev = fit_state.get(i)
    cur_ = want if prev is None else prev + 0.06 * (want - prev)
    fit_state[i] = cur_
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE.value
    cam.trackbodyid = -1
    cam.lookat[:] = cur_[:3]
    cam.distance = float(cur_[3])

  def shoot():
    """One image per view, side by side; the overlay goes on the first."""
    cam = uenv._offline_renderer._cam
    az, el, dist = cam.azimuth, cam.elevation, cam.distance
    ctype, ctrack, clook = cam.type, cam.trackbodyid, np.array(cam.lookat)
    if args.cam_fit:
      fit_state.setdefault("d0", dist)
      fit_camera(cam, uenv.cfg.viewer.env_idx)
    imgs = []
    for vname in views:
      if vname == "top":
        cam.elevation, cam.distance = -89.0, 3.6
      elif vname == "side":
        cam.azimuth, cam.elevation = az + 90.0, -8.0
      imgs.append(np.array(uenv.render(), copy=True))
      cam.azimuth, cam.elevation, cam.distance = az, el, dist
    if args.cam_fit:
      cam.type, cam.trackbodyid = ctype, ctrack
      cam.lookat[:] = clook
    return imgs

  cur_t = [0]

  def grab(t):
    cur_t[0] = t
    for i in range(n):
      uenv.cfg.viewer.env_idx = i
      imgs = shoot()
      img = imgs[0]
      red, ok, grey = (190, 40, 40), (25, 110, 60), (60, 60, 60)
      gap = float(rec["gap"][t, i])
      kind = "  (foot sweep)" if stick else "  (thrown)"
      lines = [
        (f"{runner.obstacle_name} gap {gap:+.2f} m", red if gap < 0 else ok),
        (
          f"strike {float(rec['vstrike'][t, i]):3.1f} m/s"
          + (kind if rec["strike"][t, i] > 0 else ""),
          grey,
        ),
        (f"dodged {int(n_dodged[i])}/{int(n_strikes[i])} strikes", grey),
        (f"budget z {float(rec['z'][t, i]):4.2f}  ({args.budget})", grey),
      ]
      if args.start_marker > 0:
        d0 = float(
          (
            mc.robot_anchor_pos_w[i, :2]
            - mc._ef_start_xy[i]
            - uenv.scene.env_origins[i, :2]
          ).norm()
        )
        lines.append((f"from start {d0:4.2f} m", red if d0 > args.start_marker else ok))
      frames[i].append(
        np.concatenate(
          [
            overlay(img, lines),
            *(
              overlay(im, [(f"{vn} view", (60, 60, 60))])
              for vn, im in zip(views[1:], imgs[1:], strict=False)
            ),
          ],
          axis=1,
        )
      )

  with torch.inference_mode():
    for t in range(T):
      if args.hold_strike:
        held = runner.ball if hasattr(runner, "ball") else runner.stick
        held["clock"] = torch.full_like(held["clock"], 0.5)
      obs = env.get_observations()
      full = obs["full_state"].to(device)
      rep_state = rep.represent(full)
      aux = rep.extract_aux_state(full)
      times = mc.time_steps.clone()
      rec["clip"][t] = torch.searchsorted(motion_ends, times, right=True).float()
      v, w = root_speeds(rep_state, rep.num_bodies)
      rec["v"][t], rec["w"][t] = v, w
      rec["ref_v"][t] = motion.root_lin_vel_w[times].norm(dim=-1)
      rec["ref_w"][t] = motion.root_ang_vel_w[times].norm(dim=-1)
      sim_ctx = runner._sim_context.read(uenv)
      critic_obs = runner.critic_obs_sim(rep_state, aux, times, sim_ctx)
      critic = runner.policy_learner.critic
      if student is not None:
        # Deployed controller: one forward pass of z(o, level) on the actor's
        # own inputs. No root-finding; the critic below only logs whether the
        # student's budget is certified (it does not act).
        td = runner._build_sim_obs_td(
          rep_state, aux, obs["actor"].to(device), times, sim_ctx
        )
        runner._augment_actor_td(td, aux)
        feats = runner.policy_learner.actor.obs_features(td)
        z = student(feats, torch.full_like(v, level))
        vl, vh = critic.values(critic_obs, z)
        margin = torch.maximum(vh.amax(-1) - level, vl - z)
      else:
        sol = solve_epigraph_z_star(critic, critic_obs, ef.z_min, ef.z_max, level)
        if args.budget == "zstar":
          z = sol.z_star
          if args.fallback == "argmin":
            z = torch.where(sol.feasible, sol.z_star, sol.z_argmin)
        elif args.budget == "zstar_h":
          sol_h = solve_z_star(
            critic.constraint_value, critic_obs, ef.z_min, ef.z_max, level
          )
          z = torch.where(sol_h.feasible, sol_h.z_star, sol_h.z_argmin)
        else:
          z = torch.full_like(v, float(args.budget))
        vl, vh = critic.values(critic_obs, z)
        margin = sol.min_value
        rec["feas_epi"][t] = sol.feasible.float()
      if args.safeset:
        # Safety-only membership: min over the z grid of max_i Vh_i(x, z) (raw;
        # x is in S_level iff minvh <= level). No cost branch: z_max must not
        # exclude a state for its tracking cost.
        rec["minvh"][t] = solve_z_star(
          critic.constraint_value,
          critic_obs,
          ef.z_min,
          ef.z_max,
          level,
          bisect_iters=0,
        ).min_value
      rec["z"][t], rec["margin"][t] = z, margin
      rec["vl"][t], rec["vh"][t] = vl, vh.amax(-1)
      runner._budget = z.clone()
      body = full[..., : rep.num_bodies * 3].unflatten(-1, (-1, 3))
      # Corridor points (head, chest, soles where the run has them); body stays
      # the tracked bodies for the foot statistics.
      pts = runner.corridor_points_full(full)
      h = runner.obstacle_h(pts)
      rec["hmax"][t] = h.amax(-1)
      rec["gap"][t] = runner.obstacle_gap(pts)
      rec["hit"][t] = (h > 0).any(-1).float()
      # The most violated corridor point and its height.
      k = h.argmax(-1)
      rec["hit_pt"][t] = k.float()
      rec["hit_z"][t] = pts[..., 2].gather(-1, k[:, None]).squeeze(-1)
      p = pts.gather(-2, k[:, None, None].expand(-1, 1, 3)).squeeze(-2)
      rec["pt_x"][t], rec["pt_y"][t], rec["pt_z"][t] = p[:, 0], p[:, 1], p[:, 2]
      ball_d = getattr(runner, "ball", None)
      if isinstance(ball_d, dict) and "hist" in ball_d:
        c = ball_d["hist"][:, 0]
        rec["obs_x"][t], rec["obs_y"][t], rec["obs_z"][t] = c[:, 0], c[:, 1], c[:, 2]
      if args.safeset:
        _record_obstacle(extra, t, T, runner, full, h)
      rec["strike"][t] = runner.obstacle_strike().float()
      rec["vstrike"][t] = runner.obstacle_speed()
      if stick:
        foot_z = body[:, ankles, 2]
        rec["foot_lo"][t], rec["foot_hi"][t] = foot_z.amin(-1), foot_z.amax(-1)
      active, hit = rec["strike"][t] > 0, rec["hit"][t] > 0
      ended = prev_active & ~active
      rec["strike_end"][t] = ended.float()
      rec["strike_ok"][t] = (ended & ~acc_hit).float()
      rec["strike_gap"][t] = torch.where(ended, acc_gap, 0.0)
      rec["strike_vh0"][t] = torch.where(ended, vh0, 0.0)
      rec["strike_z0"][t] = torch.where(ended, z0, 0.0)
      launch = active & ~prev_active
      vh0 = torch.where(launch, rec["vh"][t], vh0)
      z0 = torch.where(launch, rec["z"][t], z0)
      if stick:
        rec["strike_foot_lo"][t] = torch.where(ended, acc_foot_lo, 0.0)
        rec["strike_foot_hi"][t] = torch.where(ended, acc_foot_hi, 0.0)
        acc_foot_lo = torch.where(
          active,
          torch.maximum(torch.where(prev_active, acc_foot_lo, 0.0), rec["foot_lo"][t]),
          0.0,
        )
        acc_foot_hi = torch.where(
          active,
          torch.maximum(torch.where(prev_active, acc_foot_hi, 0.0), rec["foot_hi"][t]),
          0.0,
        )
      acc_gap = torch.where(
        active,
        torch.minimum(torch.where(prev_active, acc_gap, 9.0), rec["gap"][t]),
        9.0,
      )
      n_strikes += ended.float()
      n_dodged += (ended & ~acc_hit).float()
      acc_hit = active & ((acc_hit & prev_active) | hit)
      prev_active = active
      if video and args.trail:
        for i in range(n):
          if rec["strike"][t, i] > 0:
            trails[i] = (trails[i] + [obstacle_geoms(i)])[-args.trail :]
          else:
            trails[i] = []
      if video:
        cur.update(
          h=h.cpu().numpy(),
          body=pts.cpu().numpy(),
          strike=rec["strike"][t].cpu().numpy() > 0,
        )
      if video:
        grab(t)
      if "mask" in PUSHED:
        PUSHED["mask"].zero_()
      runner.step()
      if "mask" in PUSHED:
        rec["push"][t] = PUSHED["mask"].float()
      rec["fall"][t] = (tm.get_term("anchor_pos") | tm.get_term("anchor_ori")).float()
      rec["done"][t] = tm.dones.to(device).float()
      done, fell = tm.dones.bool(), rec["fall"][t] > 0
      cut = prev_active & fell
      rec["strike_end"][t] += cut.float()
      rec["strike_gap"][t] = torch.where(cut, -1.0, rec["strike_gap"][t])
      rec["strike_vh0"][t] = torch.where(cut, vh0, rec["strike_vh0"][t])
      rec["strike_z0"][t] = torch.where(cut, z0, rec["strike_z0"][t])
      if stick:
        rec["strike_foot_lo"][t] = torch.where(
          cut, acc_foot_lo, rec["strike_foot_lo"][t]
        )
        rec["strike_foot_hi"][t] = torch.where(
          cut, acc_foot_hi, rec["strike_foot_hi"][t]
        )
      n_strikes += cut.float()
      prev_active = prev_active & ~done
      acc_hit = acc_hit & ~done
      rec["err_body_pos"][t] = mc.metrics["error_body_pos"]
      rec["err_anchor_pos"][t] = mc.metrics["error_anchor_pos"]
      robot_xy = mc.robot_anchor_pos_w[:, :2]
      # Drift: horizontal anchor speed and its component away from the obstacle
      # (positive = moving away); reset steps carry no displacement.
      new_ep = tm.dones.to(device).bool()
      local_xy = robot_xy - env.unwrapped.scene.env_origins[:, :2]
      if prev_xy is not None:
        dxy = torch.where(new_ep.unsqueeze(-1), 0.0, robot_xy - prev_xy) / dt
        rec["hspeed"][t] = dxy.norm(dim=-1)
        obs_xy = _obstacle_xy(runner, local_xy)
        if obs_xy is not None:
          u = local_xy - obs_xy
          u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
          rec["away"][t] = (dxy * u).sum(-1)
      prev_xy = robot_xy.clone()
      start_xy = mc._ef_start_xy + env.unwrapped.scene.env_origins[:, :2]
      rec["err_anchor_xy_start"][t] = (robot_xy - start_xy).norm(dim=-1)
      rec["err_anchor_xy_clip"][t] = (robot_xy - mc.anchor_pos_w[:, :2]).norm(dim=-1)
      rec["reward"][t] = rm._step_reward.sum(-1) * dt
      if (t + 1) % 100 == 0:
        print(f"[{args.label}] step {t + 1}/{T} ({time.time() - t0:.0f}s)", flush=True)

  out = Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  r = {k: v.cpu().numpy() for k, v in rec.items()}
  sm_summary: dict = {}
  if sm:
    # Each env's first play: from its first frame to its first episode end (no time-out, so
    # an end is the clip's end or a fall). Later steps are dropped from every statistic.
    done = r["done"] > 0
    first = (np.cumsum(done, axis=0) - done) == 0
    ended = done.any(0)
    t_end = done.argmax(0)
    fell = ended & (r["fall"][t_end, np.arange(n)] > 0)
    completed = ended & ~fell
    clip_of = np.arange(n) % len(names)

    def plays(m):
      return {
        "plays": int(m.sum()),
        "completed": int((m & completed).sum()),
        "failed": int((m & fell).sum()),
        "unfinished": int((m & ~ended).sum()),
        "motion_completion_rate": float(
          (m & completed).sum() / max((m & ended).sum(), 1)
        ),
      }

    sm_summary = {
      "protocol": "supermimic",
      **plays(np.ones(n, bool)),
      "plays_by_clip": {names[k]: plays(clip_of == k) for k in range(len(names))},
    }
    r = {k: v[first] for k, v in r.items()}
  summary = {
    "label": args.label,
    "policy": args.ef_dir,
    "budget": args.budget,
    "level": level,
    "mode": args.mode,
    "steps": T,
    "envs": n,
    "reward_per_step": float(r["reward"].mean()),
    "fall_per_step": float(r["fall"].mean()),
    "err_body_pos": float(r["err_body_pos"].mean()),
    "err_anchor_pos": float(r["err_anchor_pos"].mean()),
    # Root xy distance to the clip's root xy now (the "reference" reward's target) and at the
    # episode's first frame (the in-place reward's target).
    "err_anchor_xy_clip": float(r["err_anchor_xy_clip"].mean()),
    "err_anchor_xy_start": float(r["err_anchor_xy_start"].mean()),
    # Drift outside strikes (every step when nothing strikes): distance from the
    # episode start (90th percentile), horizontal anchor speed and its component
    # away from the obstacle.
    "err_anchor_xy_start_p90": float(np.percentile(r["err_anchor_xy_start"], 90)),
    "hspeed_outside_strike": float(r["hspeed"][r["strike"] == 0].mean()),
    "away_speed_outside_strike": float(r["away"][r["strike"] == 0].mean()),
    "max_root_speed": float(r["v"].max()),
    "max_root_ang_speed": float(r["w"].max()),
    "p99_root_speed": float(np.percentile(r["v"], 99)),
    "p99_root_ang_speed": float(np.percentile(r["w"], 99)),
  }
  summary.update(sm_summary)
  summary.update(
    mean_z=float(r["z"].mean()),
    feasible_rate=float((r["margin"] <= 0).mean()),
  )
  vs = r["vstrike"]
  summary.update(
    strike_speed_fixed=args.strike_speed,
    collision_rate=float(r["hit"].mean()),
    collision_rate_during_strike=float(r["hit"][r["strike"] > 0].mean())
    if (r["strike"] > 0).any()
    else None,
    mean_gap=float(r["gap"].mean()),
    err_body_pos_during_strike=float(r["err_body_pos"][r["strike"] > 0].mean())
    if (r["strike"] > 0).any()
    else None,
    err_body_pos_outside_strike=float(r["err_body_pos"][r["strike"] == 0].mean()),
    fall_per_step_during_strike=float(r["fall"][r["strike"] > 0].mean())
    if (r["strike"] > 0).any()
    else None,
    strikes=int(r["strike_end"].sum()),
    strike_success_rate=float(r["strike_ok"].sum() / max(r["strike_end"].sum(), 1)),
    by_strike_speed={},
  )

  # Per clip and per motion type (dance, walk, run, ...).
  def group_stats(m):
    ends = r["strike_end"][m].sum()
    return {
      "steps": int(m.sum()),
      "strikes": int(ends),
      "strike_success_rate": float(r["strike_ok"][m].sum() / max(ends, 1)),
      "collision_rate": float(r["hit"][m].mean()),
      "reward_per_step": float(r["reward"][m].mean()),
      "err_body_pos": float(r["err_body_pos"][m].mean()),
      "fall_per_step": float(r["fall"][m].mean()),
    }

  clip_idx = r["clip"].astype(int)
  summary["by_clip"], cats = {}, {}
  for k in np.unique(clip_idx):
    name = names[k] if k < len(names) else str(k)
    summary["by_clip"][name] = group_stats(clip_idx == k)
    m = re.match(r"(?:lafan_)?([A-Za-z]+?)\d", name)
    cat = m.group(1) if m else name
    cat = {"sprint": "run", "fightAndSports": "fight"}.get(cat, cat)
    cats.setdefault(cat, []).append(k)
  summary["by_type"] = {c: group_stats(np.isin(clip_idx, ks)) for c, ks in cats.items()}
  e = r["strike_end"] > 0
  fail = e & (r["strike_ok"] == 0)
  ok = e & (r["strike_ok"] > 0)
  if fail.any():
    depth = -r["strike_gap"][fail]
    summary["failed_strikes"] = {
      "count": int(fail.sum()),
      "depth_quantiles_m": {
        q: float(np.quantile(depth, float(q))) for q in ("0.25", "0.5", "0.75", "0.9")
      },
      "depth_lt_2cm": float((depth < 0.02).mean()),
      "depth_lt_5cm": float((depth < 0.05).mean()),
      "vh_at_launch_le_0": float((r["strike_vh0"][fail] <= 0).mean()),
      "vh_at_launch_mean": float(r["strike_vh0"][fail].mean()),
      "z_at_launch_mean": float(r["strike_z0"][fail].mean()),
    }
  if ok.any():
    summary["dodged_strikes"] = {
      "count": int(ok.sum()),
      "vh_at_launch_le_0": float((r["strike_vh0"][ok] <= 0).mean()),
      "vh_at_launch_mean": float(r["strike_vh0"][ok].mean()),
      "z_at_launch_mean": float(r["strike_z0"][ok].mean()),
      "closest_gap_median_m": float(np.median(r["strike_gap"][ok])),
    }
  if stick and ok.any():
    # How the dodged sweeps were dodged: both ankles above FOOT_UP at some point
    # (a jump), only one (a lifted foot), or neither.
    FOOT_UP = 0.15
    lo, hi = r["strike_foot_lo"][ok], r["strike_foot_hi"][ok]
    summary["dodged_sweeps"] = {
      "foot_up_threshold_m": FOOT_UP,
      "both_feet_up": float((lo > FOOT_UP).mean()),
      "one_foot_up": float(((hi > FOOT_UP) & (lo <= FOOT_UP)).mean()),
      "no_foot_up": float((hi <= FOOT_UP).mean()),
      "lower_ankle_max_median_m": float(np.median(lo)),
      "higher_ankle_max_median_m": float(np.median(hi)),
    }
  for name, lo, hi in strike_bins(runner.obstacle_cfg):
    m = (vs >= lo) & (vs < hi)
    if m.any():
      summary["by_strike_speed"][name] = {
        "steps": int(m.sum()),
        "collision_rate": float(r["hit"][m].mean()),
        "feasible_rate": float((r["margin"][m] <= 0).mean()),
        "mean_z": float(r["z"][m].mean()),
        "reward_per_step": float(r["reward"][m].mean()),
        "strikes": int(r["strike_end"][m].sum()),
        "strike_success_rate": float(
          r["strike_ok"][m].sum() / max(r["strike_end"][m].sum(), 1)
        ),
      }
  if args.safeset:  # also in video mode: the per-step series of the rendered envs
    # Per step t: x_t (pre-step) quantities, and what happened in the transition t -> t+1
    # (done: the env was reset, push: a push event fired).
    # membership is decided at the boundary: keep full precision. margin = max(max_i Vh - level,
    # Vl - z) at the deployed budget z (the paper's epigraph score at level 0).
    f32 = ("minvh", "vh", "margin")
    f16 = ("z", "vl", "hmax", "gap")
    u8 = ("hit", "strike", "done", "push", "fall", "feas_epi")
    np.savez_compressed(
      out / f"{args.label}_safeset.npz",
      level=level,
      h_floor=runner.obstacle_cfg.h_floor,
      clip=r["clip"].astype(np.int16),
      **{k: r[k].astype(np.float32) for k in f32},
      **{k: r[k].astype(np.float16) for k in f16},
      **{k: r[k].astype(np.uint8) for k in u8},
      vstrike=r["vstrike"].astype(np.float16),
      err_body_pos=r["err_body_pos"].astype(np.float16),
      **{k: v.cpu().numpy() for k, v in extra.items()},
      corridor_names=np.array(runner._spec().names),
    )
    summary["safeset_file"] = f"{args.label}_safeset.npz"
  if not video and args.pin_start is not None and not args.displace:
    keep = ("err_anchor_xy_start", "err_anchor_xy_clip", "hspeed", "fall", "z", "v")
    np.savez(out / f"{args.label}_series.npz", **{k: r[k] for k in keep})
  if not video and args.displace:
    keep = (
      "err_anchor_xy_start",
      "hspeed",
      "fall",
      "done",
      "z",
      "v",
      "w",
      "margin",
      "err_body_pos",
      "clip",
    )
    np.savez(
      out / f"{args.label}_series.npz",
      **{k: r[k] for k in keep},
      **{f"disp_{k}": v.cpu().numpy() for k, v in disp.items()},
    )
  if video:
    summary["clips"] = {}
    np.savez(out / f"{args.label}_series.npz", clips=np.array(clips), **r)
    fps = round(1.0 / dt)
    for i, c in enumerate(clips):
      write_mp4(out / f"{args.label}_{c}.mp4", frames[i], fps)
      summary["clips"][c] = {
        "start_frame_in_clip": int(start_frames[i]) - clip_starts[i],
        "max_root_speed": float(r["v"][:, i].max()),
        "max_ref_speed": float(r["ref_v"][:, i].max()),
        "max_root_ang_speed": float(r["w"][:, i].max()),
        "max_ref_ang_speed": float(r["ref_w"][:, i].max()),
        "err_body_pos": float(r["err_body_pos"][:, i].mean()),
        "falls": int(r["fall"][:, i].sum()),
        "reward_per_step": float(r["reward"][:, i].mean()),
        "collision_rate": float(r["hit"][:, i].mean()),
        "min_gap": float(r["gap"][:, i].min()),
        "strikes": int(r["strike_end"][:, i].sum()),
        "strikes_dodged": int(r["strike_ok"][:, i].sum()),
        "file": f"{args.label}_{c}.mp4",
      }
  (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
  print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=1))


if __name__ == "__main__":
  main()
