"""Export a SuperSafe policy to ONNX: one file per (budget variant, motion clip).

The graph follows mjlab's motion-tracking deploy contract (batch 1, the reference clip
baked in) and adds the obstacle and the safety budget; ``docs/deploy.md`` has the inputs
and outputs. The budget network (the distilled z student) is inside the graph with its
level fixed, so one file is one complete controller.

Variants (``--variants``, comma list):
  z<v>        a constant budget, e.g. z0 (tracking only)
  level<L>    the z student (``--student``) at level L, e.g. level0, level-0.2

  python src/supersafe/scripts/export_onnx.py --ef-dir <run> --student <run>/zstudent.pt \\
    --registry-file data/lafan40/registry.txt --motion-dir data/lafan40 \\
    --variants z0,level0,level-0.2 --clips dance1_subject2 --out-dir onnx/ [--check 64]

``--check N`` runs N simulated envs and compares the exported graph with the PyTorch
policy every step (also with the obstacle and the robot marked lost); needs onnxruntime
(``uv sync --extra onnx``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from supermimic.runners.exporter import _tracking_metadata

from supersafe.deploy.exporter import (
  EF_OBSTACLES,
  SuperSafeDeploy,
  ef_input_names,
  export_supersafe,
)
from supersafe.epigraph.networks import ZStudent
from supersafe.scripts import eval as ev


def parse_variant(v: str) -> dict:
  if v.startswith("level"):
    return {"name": v, "level": float(v[len("level") :]), "z_fixed": None}
  if v.startswith("z"):
    return {"name": v, "level": None, "z_fixed": float(v[1:])}
  raise ValueError(f"unknown variant {v!r} (z<v> or level<L>)")


def temporal_to_term_major(hist: torch.Tensor, widths: list[int]) -> torch.Tensor:
  """(B, H, sum w) frame-major -> mjlab's term-major flat layout (inverse of term_major_to_temporal)."""
  parts, off = [], 0
  for w in widths:
    parts.append(hist[..., off : off + w].flatten(-2))
    off += w
  return torch.cat(parts, -1)


def load_student(path: Path, device) -> tuple[ZStudent, dict]:
  ck = torch.load(path, map_location=device, weights_only=False)
  st = ZStudent(ck["in_dim"], tuple(ck["hidden"]), ck["z_min"], ck["z_max"])
  st.load_state_dict(ck["state_dict"])
  return st.to(device).eval(), ck


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--ef-dir", required=True)
  ap.add_argument(
    "--student", default=None, help="z student checkpoint (needed by level<L> variants)"
  )
  ap.add_argument("--name", default="supersafe", help="file prefix")
  ap.add_argument("--variants", default="z0,level0")
  ap.add_argument(
    "--clips", default="", help="comma list (default: all registry clips)"
  )
  ap.add_argument("--out-dir", required=True)
  ap.add_argument("--registry-file", required=True)
  ap.add_argument("--motion-dir", required=True)
  ap.add_argument(
    "--cfg-file",
    default=None,
    help="reference run config (default: configs/supersafe_base.json)",
  )
  ap.add_argument(
    "--check", type=int, default=0, help="parity check on this many sim envs (0: skip)"
  )
  ap.add_argument("--check-steps", type=int, default=300)
  args = ap.parse_args()
  ef_dir = Path(args.ef_dir)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  sys.argv = [
    "eval",
    "--label",
    "onnx",
    "--ef-dir",
    str(ef_dir),
    *(["--cfg-file", args.cfg_file] if args.cfg_file else []),
    "--registry-file",
    args.registry_file,
    "--motion-dir",
    args.motion_dir,
    "--out-dir",
    args.out_dir,
    "--mode",
    "stats",
    "--num-envs",
    str(max(args.check, 1)),
    "--keep-push",
    "--seed",
    "7",
  ]
  env, runner, ef, names, _ = ev.build(ev.parse(), device)
  kind = getattr(runner, "obstacle_name", "")
  if kind not in EF_OBSTACLES or runner._actor_extra()[0] is None:
    raise SystemExit(
      f"ball or ground_stick runs with an obstacle view only, got {kind!r}"
    )
  args.kind = kind
  actor = runner.policy_learner.actor
  rep = runner._representation
  widths = rep.proprio_term_widths(runner._num_actions)
  motion = runner.motion
  ends = motion.motion_ends.tolist()
  starts = [0, *ends[:-1]]
  goal_dim = next(ts for ts in actor.task_specs if ts.name == "motion").goal_dim
  obs_dim = actor.history_length * sum(widths) + goal_dim
  obst_dim = runner._actor_extra()[1]
  clips = args.clips.split(",") if args.clips else names
  _, per_frame, layout, lost_text = EF_OBSTACLES[kind]
  n_frames = obst_dim // per_frame
  out = Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  base = _tracking_metadata(env.unwrapped, args.name)
  actor_terms = list(base["observation_names"])
  goal_names = [
    n
    for n in env.unwrapped.observation_manager.active_terms["goal"]
    if n != "motion_anchor_pos_b"
  ]
  base["observation_names"] = actor_terms + goal_names
  base["observation_history_lengths"] = [actor.history_length] * len(actor_terms) + [
    1
  ] * len(goal_names)

  variants = [parse_variant(v) for v in args.variants.split(",")]
  student, student_ck = None, None
  if any(v["level"] is not None for v in variants):
    if not args.student:
      raise SystemExit("level<L> variants need --student")
    student, student_ck = load_student(Path(args.student), device)
    for v in variants:
      if v["level"] is not None and v["level"] not in [
        round(x, 3) for x in student_ck["levels"]
      ]:
        print(
          f"[WARN] {v['name']}: level {v['level']} not among the student's training levels {student_ck['levels']}"
        )
  report = []
  for v in variants:
    st = student if v["level"] is not None else None
    vdir = out / f"{args.name}-{v['name']}"
    vdir.mkdir(exist_ok=True)
    for c in clips:
      i = names.index(c)
      s, e = starts[i], ends[i]
      mod = SuperSafeDeploy(
        actor,
        st,
        v["level"],
        v["z_fixed"],
        widths,
        motion,
        s,
        e,
        obstacle=kind,
        obstacle_dim=obst_dim,
        dt=float(env.unwrapped.step_dt),
      )
      meta = dict(base)
      meta.update(
        {
          "ef_variant": v["name"],
          "obstacle": kind,
          "student_tau": student_ck["tau"] if st is not None else "",
          "budget": "student z(o, level)" if st is not None else "fixed",
          "level": "" if v["level"] is None else v["level"],
          "z_fixed": "" if v["z_fixed"] is None else v["z_fixed"],
          "z_range": [ef.z_min, ef.z_max],
          "motion_clip": c,
          "motion_frames": e - s,
          "motion_fps": round(1.0 / env.unwrapped.step_dt),
          "obs_layout": f"term-major proprio history {actor.history_length} frames oldest first {widths} + goal "
          f"{goal_dim} (command 10x58, motion_anchor_ori_b 10x6)",
          "obstacle_layout": layout.format(frames=n_frames),
          "obstacle_dim": obst_dim,
          "estimator": ""
          if actor.estimator is None
          else f"state estimator + last {actor.est_raw_frames} raw frames",
          "ball_valid": "(1, 1): 1 = obstacle is a live mocap reading; 0 (or any non-finite obstacle value) = "
          f"obstacle lost: z = 0 (tracking only) and the actor sees a placeholder that never "
          f"attacks: {lost_text}. After a loss, set 1 again only once the "
          f"{n_frames}-frame history holds {n_frames} real readings.",
          "inputs": ef_input_names(mod),
          "outputs": [
            "actions",
            "z",
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
          ],
          "origin": "(1, 2): the episode's start point (robot root xy when the run started) put through the "
          "obstacle's transform as a fixed point at the pelvis height, its xy in the pelvis frame. "
          "Kept when only the obstacle is lost (ball_valid = 0, torso_valid = 1: z = 0, tracking only, "
          "the pull back to the start stays on); replaced by (0, 0) inside the graph (no pull back) "
          "when torso_valid = 0 or on non-finite input"
          if mod.has_origin
          else "",
          "torso_valid": "(1, 1): 1 = the mocap pelvis pose is live; 0 (or a non-finite origin) = robot lost: "
          "the obstacle and the origin both lose their frame, so the obstacle is treated as lost "
          "(z = 0, placeholder) and origin = (0, 0), whatever ball_valid says. Origin has no "
          "history: set 1 again as soon as the pelvis pose is back"
          if mod.has_origin
          else "",
        }
      )
      export_supersafe(
        mod, str(vdir / f"{args.name}-{v['name']}-{c}.onnx"), obs_dim, obst_dim, meta
      )
    print(
      f"[export] {vdir.name}: {len(clips)} files, {sum(f.stat().st_size for f in vdir.glob('*.onnx')) / 1e6:.0f} MB"
    )
    report.append({"variant": v["name"], "dir": str(vdir)})
  (out / "export.json").write_text(
    json.dumps({"variants": report, "clips": clips}, indent=1)
  )

  if args.check:
    check(
      args,
      env,
      runner,
      actor,
      student,
      variants,
      widths,
      obs_dim,
      out,
      names,
      clips,
      starts,
      ends,
      motion,
      device,
    )


def check(
  args,
  env,
  runner,
  actor,
  student,
  variants,
  widths,
  obs_dim,
  out,
  names,
  clips,
  starts,
  ends,
  motion,
  device,
):
  """Open-loop parity on simulator states: PyTorch path (as scripts/eval.py's student mode)
  vs the exported graph, every step, all variants; the sim runs on the first variant's actions."""
  import onnxruntime as ort

  rep = runner._representation
  clip0 = clips[
    0
  ]  # the graph part does not depend on the clip; any exported file will do
  sessions = {}
  for v in variants:
    p = out / f"{args.name}-{v['name']}" / f"{args.name}-{v['name']}-{clip0}.onnx"
    sessions[v["name"]] = ort.InferenceSession(
      str(p), providers=["CPUExecutionProvider"]
    )
  env.reset()
  runner._seed_sim_history()
  err = {
    v["name"]: {"a": 0.0, "z": 0.0, "a_lost": 0.0, "a_nan": 0.0, "z_lost": 0.0}
    for v in variants
  }
  key, width = runner._actor_extra()
  lost_fn, per_frame, _, _ = EF_OBSTACLES[args.kind]
  kk = torch.arange(width // per_frame, dtype=torch.float32, device=device)
  dt = float(env.unwrapped.step_dt)
  amax = 0.0
  t0 = time.time()
  with torch.inference_mode():
    for _ in range(args.check_steps):
      obs = env.get_observations()
      full = obs["full_state"].to(device)
      rep_state, aux = rep.represent(full), rep.extract_aux_state(full)
      times = runner.motion_cmd.time_steps.clone()
      sim_ctx = runner._sim_context.read(env.unwrapped)
      td = runner._build_sim_obs_td(
        rep_state, aux, obs["actor"].to(device), times, sim_ctx
      )
      runner._augment_actor_td(td, aux)
      feats = actor.obs_features(td)
      onnx_obs = (
        torch.cat(
          [temporal_to_term_major(td["history"], widths), td["goal_motion"]], -1
        )
        .cpu()
        .numpy()
      )
      obst = td[key].cpu().numpy()
      has_origin = "origin" in td.keys()
      org = td["origin"].cpu().numpy() if has_origin else None
      extra_in = (
        {"origin": org, "torso_valid": np.ones((org.shape[0], 1), np.float32)}
        if has_origin
        else {}
      )
      ts_t = torch.randint(0, 3000, (onnx_obs.shape[0], 1), device=device).float()
      ts = ts_t.cpu().numpy()
      one = np.ones((onnx_obs.shape[0], 1), np.float32)
      nan = np.full_like(obst, np.nan)
      fake = lost_fn(ts_t.cpu(), kk.cpu(), dt).to(device)
      z_drive = None
      for v in variants:
        if v["level"] is not None:
          z = student(feats, torch.full((feats.shape[0],), v["level"], device=device))
        else:
          z = torch.full((feats.shape[0],), v["z_fixed"], device=device)
        td["budget"] = z
        a = actor(td)
        sess, e = sessions[v["name"]], err[v["name"]]
        a_o, z_o = sess.run(
          ["actions", "z"],
          {
            "obs": onnx_obs,
            "time_step": ts,
            "obstacle": obst,
            "ball_valid": one,
            **extra_in,
          },
        )[:2]
        e["a"] = max(e["a"], float(np.abs(a_o - a.cpu().numpy()).max()))
        e["z"] = max(e["z"], float(np.abs(z_o[:, 0] - z.cpu().numpy()).max()))
        # Obstacle lost: PyTorch actor with z = 0 and the placeholder (origin kept), vs
        # ball_valid = 0 and vs a NaN obstacle.
        lost = td.clone()
        lost["budget"], lost[key] = torch.zeros_like(z), fake
        a_l = actor(lost).cpu().numpy()
        a_o0, z_o0 = sess.run(
          ["actions", "z"],
          {
            "obs": onnx_obs,
            "time_step": ts,
            "obstacle": obst,
            "ball_valid": 0 * one,
            **extra_in,
          },
        )[:2]
        a_on = sess.run(
          ["actions"],
          {
            "obs": onnx_obs,
            "time_step": ts,
            "obstacle": nan,
            "ball_valid": one,
            **extra_in,
          },
        )[0]
        if (
          has_origin
        ):  # robot lost: also origin (0, 0); via torso_valid = 0 and via a NaN origin
          lost["origin"] = torch.zeros_like(lost["origin"])
          a_t = actor(lost).cpu().numpy()
          a_ot, z_ot = sess.run(
            ["actions", "z"],
            {
              "obs": onnx_obs,
              "time_step": ts,
              "obstacle": obst,
              "ball_valid": one,
              "origin": org,
              "torso_valid": 0 * one,
            },
          )[:2]
          a_onan = sess.run(
            ["actions"],
            {
              "obs": onnx_obs,
              "time_step": ts,
              "obstacle": obst,
              "ball_valid": one,
              "origin": np.full_like(org, np.nan),
              "torso_valid": one,
            },
          )[0]
          e["a_torso_lost"] = max(
            e.get("a_torso_lost", 0.0), float(np.abs(a_ot - a_t).max())
          )
          e["z_torso_lost"] = max(e.get("z_torso_lost", 0.0), float(np.abs(z_ot).max()))
          e["a_origin_nan"] = max(
            e.get("a_origin_nan", 0.0), float(np.abs(a_onan - a_t).max())
          )
        e["a_lost"] = max(e["a_lost"], float(np.abs(a_o0 - a_l).max()))
        e["a_nan"] = max(e["a_nan"], float(np.abs(a_on - a_l).max()))
        e["z_lost"] = max(e["z_lost"], float(np.abs(z_o0).max()))
        amax = max(amax, float(a.abs().max()))
        if z_drive is None:
          z_drive = z
      runner._budget = z_drive.clone()
      runner.step()
  # Baked reference: ONNX outputs at a few time steps vs the motion loader.
  ref_err = 0.0
  for c in clips:
    i = names.index(c)
    s, e = starts[i], ends[i]
    v = variants[0]
    sess = ort.InferenceSession(
      str(out / f"{args.name}-{v['name']}" / f"{args.name}-{v['name']}-{c}.onnx"),
      providers=["CPUExecutionProvider"],
    )
    for k in (0, (e - s) // 2, e - s - 1):
      feed = {
        "obs": np.zeros((1, obs_dim), np.float32),
        "time_step": np.array([[k]], np.float32),
        "obstacle": np.zeros((1, runner._actor_extra()[1]), np.float32),
        "ball_valid": np.ones((1, 1), np.float32),
      }
      if "origin" in [i.name for i in sess.get_inputs()]:
        feed["origin"], feed["torso_valid"] = (
          np.zeros((1, 2), np.float32),
          np.ones((1, 1), np.float32),
        )
      o = sess.run(None, feed)
      bp, _, _, _ = motion.body_state(
        torch.tensor([s + k], device=motion.joint_pos.device)
      )
      ref_err = max(
        ref_err,
        float(np.abs(o[2][0] - motion.joint_pos[s + k].cpu().numpy()).max()),
        float(np.abs(o[4][0] - bp[0].cpu().numpy()).max()),
      )
  res = {
    "envs": args.check,
    "steps": args.check_steps,
    "max_abs_action": amax,
    "max_err": err,
    "reference_max_err": ref_err,
    "seconds": round(time.time() - t0),
  }
  (out / "parity.json").write_text(json.dumps(res, indent=1))
  print("[check]", json.dumps(res))


if __name__ == "__main__":
  main()
