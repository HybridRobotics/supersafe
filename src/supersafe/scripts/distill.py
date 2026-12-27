"""Distill the privileged budget z*(x) into an observation-only z(o, level).

The teacher solves z*(x) every step with the privileged critic (EFPPO's outer
problem, Eq. 14, at a given level). The student sees only what the actor sees
(its decoder input without the budget) plus the level. Data come from the
simulator with the trained actor in the loop; control passes from the teacher
to the student over the run (DAgger), so the student is trained on the states
its own budgets lead to. The loss is an expectile (tau > 0.5) because a budget
that is too low is the unsafe direction.

  python src/supersafe/scripts/distill.py --ef-dir <run dir> \\
    --registry-file data/lafan40/registry.txt --motion-dir data/lafan40 \\
    --levels 0,-0.2,-0.4 --tau 0.9
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from supermimic.scripts.train_utils import setup_device

from supersafe.config import DEFAULT_CFG_FILE
from supersafe.epigraph.networks import ZStudent
from supersafe.epigraph.rootfind import solve_epigraph_z_star
from supersafe.scripts.eval import build


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--ef-dir", required=True)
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
  ap.add_argument("--ball-cfg", default=None)
  ap.add_argument("--levels", default="0,-0.4")
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--steps", type=int, default=6000)
  ap.add_argument("--teacher-steps", type=int, default=1500)
  ap.add_argument("--handover-steps", type=int, default=3000)
  ap.add_argument("--store-envs", type=int, default=512)
  ap.add_argument("--buffer", type=int, default=600_000)
  ap.add_argument("--batch", type=int, default=2048)
  ap.add_argument("--updates", type=int, default=2)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--tau", type=float, default=0.9)
  ap.add_argument("--hidden", default="256,128")
  ap.add_argument("--seed", type=int, default=3)
  ap.add_argument("--out", default=None, help="default: <ef-dir>/zstudent.pt")
  args = ap.parse_args()

  device = setup_device(None)
  torch.manual_seed(args.seed)
  ns = argparse.Namespace(
    ef_dir=args.ef_dir,
    registry_file=args.registry_file,
    motion_dir=args.motion_dir,
    cfg_run=args.cfg_run,
    cfg_file=args.cfg_file,
    num_envs=args.num_envs,
    seed=args.seed,
    mode="stats",
    keep_push=True,
    strike_speed=0.0,
    ball_cfg=args.ball_cfg,
    clips="",
    frames=0,
    width=0,
    height=0,
  )
  env, runner, ef, _, _ = build(ns, device)
  runner._flush_normalization = lambda: runner._pending_norm_updates.clear()
  actor, critic = runner.policy_learner.actor, runner.policy_learner.critic
  uenv = env.unwrapped
  rep, mc, tm = runner._representation, runner.motion_cmd, uenv.termination_manager
  n = env.num_envs
  levels = torch.tensor([float(v) for v in args.levels.split(",")], device=device)
  L = len(levels)

  # Capture the actor's features inside the runner step; hand the budget to the
  # student for the envs it controls.
  cap: dict[str, torch.Tensor] = {}
  ctrl = {"student": torch.zeros(n, dtype=torch.bool, device=device)}
  env_level = torch.randint(L, (n,), device=device)
  student: ZStudent | None = None
  orig_aug = runner._augment_actor_td

  def aug(td, aux):
    orig_aug(td, aux)
    f = actor.obs_features(td)
    cap["f"] = f
    if student is not None and ctrl["student"].any():
      zs = student(f, levels[env_level])
      td["budget"] = torch.where(ctrl["student"], zs, td["budget"])

  runner._augment_actor_td = aug

  buf_f: torch.Tensor | None = None
  buf_z = torch.zeros(args.buffer, L, device=device)
  size, head = 0, 0
  opt = None
  log: list[dict] = []
  runner._seed_sim_history()  # proprio actors read a sensor history
  t0 = time.time()
  for step in range(args.steps):
    with torch.no_grad():
      obs = env.get_observations()
      full = obs["full_state"].to(device)
      rep_state, aux = rep.represent(full), rep.extract_aux_state(full)
      times = mc.time_steps.clone()
      sim_ctx = runner._sim_context.read(uenv)
      x = runner.critic_obs_sim(rep_state, aux, times, sim_ctx)
      labels = []
      for lv in levels.tolist():
        sol = solve_epigraph_z_star(critic, x, ef.z_min, ef.z_max, lv)
        labels.append(torch.where(sol.feasible, sol.z_star, sol.z_argmin))
      labels = torch.stack(labels, -1)  # (n, L)
      runner._budget = labels.gather(1, env_level.unsqueeze(1)).squeeze(1).clone()
    runner.step()
    feats = cap["f"].clone()  # outside inference mode: a normal tensor

    if buf_f is None:
      buf_f = torch.zeros(
        args.buffer, feats.shape[1], device=device, dtype=torch.float16
      )
      hidden = tuple(int(h) for h in args.hidden.split(","))
      student = ZStudent(feats.shape[1], hidden, ef.z_min, ef.z_max).to(device)
      opt = torch.optim.Adam(student.parameters(), lr=args.lr)
      print(f"[INFO] student input dim {feats.shape[1]}, levels {levels.tolist()}")
    idx = torch.randperm(n, device=device)[: args.store_envs]
    k = len(idx)
    pos = (head + torch.arange(k, device=device)) % args.buffer
    buf_f[pos] = feats[idx].half()
    buf_z[pos] = labels[idx]
    head, size = (head + k) % args.buffer, min(size + k, args.buffer)

    # Handover: the share of envs the student drives grows from 0 to 1.
    beta = min(max((step - args.teacher_steps) / max(args.handover_steps, 1), 0.0), 1.0)
    done = tm.dones.to(device).bool()
    redraw = done | (torch.rand(n, device=device) < 0.005)
    env_level = torch.where(redraw, torch.randint(L, (n,), device=device), env_level)
    ctrl["student"] = torch.where(
      redraw, torch.rand(n, device=device) < beta, ctrl["student"]
    )

    if size >= 20 * args.batch:
      student.train()
      for _ in range(args.updates):
        b = torch.randint(size, (args.batch,), device=device)
        f = buf_f[b].float().repeat(L, 1)
        lv = levels.repeat_interleave(args.batch)
        target = buf_z[b].T.reshape(-1)
        u = target - student(f, lv)
        w = torch.where(u > 0, args.tau, 1.0 - args.tau)
        loss = (w * u.pow(2)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
      student.eval()
      if step % 250 == 0:
        with torch.no_grad():
          pred = torch.stack([student(feats, levels[i]) for i in range(L)], -1)
          err = pred - labels
          rec = dict(
            step=step,
            beta=beta,
            loss=float(loss),
            mae=[float(e) for e in err.abs().mean(0)],
            under_0p5=[float(e) for e in (err < -0.5).float().mean(0)],
            label_mean=[float(v) for v in labels.mean(0)],
            elapsed=time.time() - t0,
          )
        log.append(rec)
        print(json.dumps(rec), flush=True)

  out = Path(args.out) if args.out else Path(args.ef_dir) / "zstudent.pt"
  out.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    dict(
      state_dict=student.state_dict(),
      in_dim=buf_f.shape[1],
      hidden=tuple(int(h) for h in args.hidden.split(",")),
      z_min=ef.z_min,
      z_max=ef.z_max,
      levels=levels.tolist(),
      tau=args.tau,
      args=vars(args),
      log=log,
    ),
    out,
  )
  print("saved", out)


if __name__ == "__main__":
  main()
