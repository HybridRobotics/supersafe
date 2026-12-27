"""Train SuperSafe on the G1: motion tracking while dodging an obstacle.

The runner config (world model, policy, sampling, network sizes) is read from a
reference SuperMimic run config, by default ``configs/supersafe_base.json``; the
reward and termination are the task's own. SuperSafe adds the obstacle
(``--scenario ball | ground_stick``), its safe set and the budget-conditioned actor
and critics (:mod:`supersafe.solver`).

Every default is the paper's setting (EFHumanoidCfg, BallCfg, GroundStickCfg and the
proprioceptive actor with the state estimator); ``--sim2real`` switches to the
hardware policy (in-place tracking, the start point as an input, a 1 m limit around
it). Flags given explicitly override both.

  python src/supersafe/scripts/train.py --scenario ball \
    --registry-file configs/lafan40.txt --motion-dir data/lafan40 --run-name ef_bodyball
"""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

import mjlab.tasks  # noqa: F401
import supermimic.tasks  # noqa: F401
import wandb
from mjlab.tasks.registry import load_env_cfg
from supermimic.scripts.train_utils import (
  create_env,
  download_registry_motions,
  setup_device,
)

from supersafe.config import (
  DEFAULT_CFG_FILE,
  SIM2REAL,
  EFHumanoidCfg,
  fetch_run_config,
  load_runner_cfg,
)
from supersafe.inner.start_point import apply_global_pos_target
from supersafe.obstacles.ball import BallCfg
from supersafe.obstacles.ground_stick import GroundStickCfg
from supersafe.solver import INNER_SOLVERS, TASK

# Corridor set per scenario (the paper's): the ground stick needs sole spheres.
CORRIDORS = {"ball": "body16", "ground_stick": "body16_feet"}


def _flag(s: str) -> bool:
  """A boolean CLI value: 1/true/yes or 0/false/no."""
  if s.lower() in ("1", "true", "yes"):
    return True
  if s.lower() in ("0", "false", "no"):
    return False
  raise argparse.ArgumentTypeError(f"expected a boolean, got {s!r}")


def main() -> None:
  ap = argparse.ArgumentParser()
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
  ap.add_argument(
    "--registry-file", required=True, help="comma-separated registry names"
  )
  ap.add_argument(
    "--motion-dir",
    default=None,
    help="local copies <dir>/<clip>.npz of the registry motions (used instead of W&B)",
  )
  ap.add_argument("--max-iterations", type=int, default=40001)
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--save-interval", type=int, default=1000)
  ap.add_argument(
    "--log-interval", type=int, default=None, help="default: the reference run's"
  )
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--run-name", required=True)
  ap.add_argument(
    "--wandb-entity", default=None, help="default: your W&B default entity"
  )
  ap.add_argument("--wandb-project", default="supersafe")
  ap.add_argument(
    "--actor-obs",
    choices=["rep_state", "proprio"],
    default="proprio",
    help="actor input: the proprioceptive sensor history (the paper) or the full state",
  )
  ap.add_argument(
    "--history-length", type=int, default=10, help="sensor frames (proprio only)"
  )
  ap.add_argument(
    "--estimator",
    type=_flag,
    default=True,
    help="state estimator on the proprio history",
  )
  ap.add_argument(
    "--est-raw-frames",
    type=int,
    default=2,
    help="raw sensor frames the actor sees next to the estimate",
  )
  ap.add_argument("--est-hidden-dims", default=None, help="e.g. 512,512")
  for f in fields(EFHumanoidCfg):
    if f.type in ("float", "int", "str"):
      ap.add_argument(
        f"--{f.name.replace('_', '-')}",
        type=eval(f.type),
        default=None,
        help=f"default {f.default!r} (EFHumanoidCfg)",
      )
  ap.add_argument(
    "--sim2real",
    action="store_true",
    help="the hardware policy: " + ", ".join(f"{k}={v}" for k, v in SIM2REAL.items()),
  )
  ap.add_argument("--bptt", action="store_true", help="pure BPTT (no critic bootstrap)")
  ap.add_argument(
    "--scenario",
    choices=["ball", "ground_stick"],
    required=True,
    help="ball: a ball orbiting the robot and thrown at it (--ball-*); "
    "ground_stick: a long stick sliding along the ground through the feet (--gstick-*)",
  )
  for prefix, cls in (("ball", BallCfg), ("gstick", GroundStickCfg)):
    for f in fields(cls):
      ap.add_argument(
        f"--{prefix}-{f.name.replace('_', '-')}",
        type={"str": str, "bool": _flag}.get(f.type, float),
        default=None,
      )
  ap.add_argument(
    "--inner-solver",
    choices=sorted(INNER_SOLVERS),
    default="supermimic",
    help="how the inner problem is solved (supersafe.solver)",
  )
  ap.add_argument(
    "--init-dir",
    default=None,
    help="warm start: load world_model.pt, actor.pt and critic.pt from this run dir",
  )
  args = ap.parse_args()

  # EFHumanoidCfg: its defaults, the scenario's corridors, --sim2real, explicit flags.
  ef_kw = {"corridors": CORRIDORS[args.scenario], **(SIM2REAL if args.sim2real else {})}
  ef_kw |= {
    f.name: getattr(args, f.name)
    for f in fields(EFHumanoidCfg)
    if getattr(args, f.name, None) is not None
  }
  ef = EFHumanoidCfg(**ef_kw, bootstrap=not args.bptt)
  device = setup_device(None)

  if args.wandb_entity:
    orig_init = wandb.init
    wandb.init = lambda **kw: orig_init(entity=args.wandb_entity, **kw)  # noqa: E731
  cfg = load_runner_cfg(fetch_run_config(args.cfg_run, args.cfg_file))
  cfg.max_iterations = args.max_iterations
  cfg.save_interval = args.save_interval
  if args.log_interval:
    cfg.log_interval = args.log_interval
  cfg.run_name = args.run_name
  cfg.wandb_project = args.wandb_project
  cfg.wandb_run_path = None
  cfg.actor_obs = args.actor_obs
  cfg.history_length = args.history_length
  cfg.estimator = args.estimator
  cfg.est_raw_frames = args.est_raw_frames
  if args.est_hidden_dims:
    cfg.est_hidden_dims = tuple(int(x) for x in args.est_hidden_dims.split(","))

  registry = Path(args.registry_file).read_text().strip()
  env_cfg = load_env_cfg(TASK, play=False)
  env_cfg.seed = args.seed
  apply_global_pos_target(env_cfg, ef.global_pos_target, ef.global_pos_std)
  if args.motion_dir:
    names = [n.strip().split("/")[-1].split(":")[0] for n in registry.split(",")]
    files = [str(Path(args.motion_dir) / f"{n}.npz") for n in names]
    env_cfg.commands["motion"].motion_file = files
    print(f"[INFO] {len(files)} local motions from {args.motion_dir}")
  else:
    env_cfg.commands["motion"].motion_file = download_registry_motions(registry)
  env_cfg.commands["motion"].sampling_mode = (
    "external" if cfg.sampling_mode == "return" else cfg.sampling_mode
  )
  env = create_env(env_cfg, args.num_envs, device)
  print(f"[INFO] EF safe set: {ef}")

  def scenario_cfg(prefix: str, cls):
    return cls(
      **{
        f.name: {"int": int, "str": str, "bool": bool}.get(f.type, float)(
          getattr(args, f"{prefix}_{f.name}")
        )
        for f in fields(cls)
        if getattr(args, f"{prefix}_{f.name}") is not None
      }
    )

  scen = (
    scenario_cfg("ball", BallCfg)
    if args.scenario == "ball"
    else scenario_cfg("gstick", GroundStickCfg)
  )
  print(f"[INFO] Scenario: {scen}")
  solver = INNER_SOLVERS[args.inner_solver](env, cfg, ef, scen, device=device)
  if args.init_dir:
    solver.load(args.init_dir)
    print(f"[INFO] Warm start from {args.init_dir}")
  solver.train()


if __name__ == "__main__":
  main()
