"""SuperSafe settings and the reference SuperMimic run config they extend."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, ClassVar

from supermimic.runners.run_config import load_runner_cfg as load_supermimic_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg

DEFAULT_CFG_FILE = (
  Path(__file__).resolve().parents[2] / "configs" / "supersafe_base.json"
)
"""env_cfg + runner_cfg of the SuperMimic run SuperSafe builds on."""


@dataclass
class EFHumanoidCfg:
  """SuperSafe settings; the defaults are the paper's. Saved as ``efppo.json`` in the run."""

  z_min: float = 0.0
  z_max: float = 5.0
  """Budget range [z_min, z_max] of the actor, the critics and the root finding."""
  z_mean: float = 2.5
  z_scale: float = 1.5
  """Input normalisation of the z-encoder."""
  nz_enc: int = 16
  safe_level: float = 0.0
  """Root-finding level on ``max_i Vh_i`` at deployment."""
  h_dead: float = 1.0
  """Constraint value of the absorbing state after a termination."""
  bootstrap: bool = True
  """Actor-critic (bootstrap both branches at step H) or pure BPTT."""
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  emphasize_clips: str = "dance"
  """Comma-separated name fragments: clips whose name contains one get
  ``emphasize_share`` of the resets on top of the return-based sampler."""
  emphasize_share: float = 0.2
  gamma_h: float = 0.998
  """Discount of the constraint value recursion only (0 = the policy's gamma).
  A discounted ``Vh`` sees a violation of depth ``h_c`` only
  ``ln(1 + h_c / |h_floor|) / -ln(gamma_h)`` steps ahead, so shallow contacts
  need ``gamma_h`` close to 1. The cost branch and budget keep ``gamma``."""
  budget_resample_prob: float = 0.02
  """Per-step probability of redrawing a simulator env's budget from
  U[z_min, z_max]. Without it the budget dynamics drift to z_min or z_max and
  the data covers one behaviour; with it the buffer (and the critics) also see
  the states that low or high budgets visit."""
  corridors: str = "body16"
  """Corridor set (corridors.py): body14 (the 14 tracked bodies), body16 (+ head and
  chest; the ball), body16_feet (body16 with sole spheres for the ankles; the ground
  stick)."""
  obs_frames: int = 10
  """Frames of obstacle history the actor sees, as motion capture delivers them
  (obstacle_obs.py)."""
  obs_noise: float = 0.003
  """Uniform noise half-width [m] on every obstacle point the actor sees."""
  obs_delay_max: int = 1
  """Per-episode latency of the actor's obstacle view, drawn from 0..obs_delay_max
  control steps."""
  global_pos_target: str = "reference"
  """Target of the global root-position reward (sim and world model): reference
  (the clip's root, the robot follows the clip around) or start (the clip's root
  xy pinned at the episode's first frame, height from the clip: the robot stays
  where it started; sim-to-real)."""
  global_pos_std: float = 0.0
  """Width [m] of the global root-position reward ``exp(-e^2 / std^2)`` in the
  simulator and the world model. 0 = mjlab's 0.3 m (flat beyond ~0.6 m)."""
  origin_obs: int = 0
  """1 = the actor (and the z student) sees the episode's start point: the robot
  root xy at reset, as a fixed point put through the obstacles' transform (root
  frame), its xy; ``origin`` (2). The world model is unchanged: in imagination the
  feature is computed from the predicted root pose."""
  origin_bias: float = 0.5
  """Radius [m] of the per-episode offset of the observed start point (uniform on
  the disk, fixed for the episode): the robot learns to stay roughly near it."""
  origin_noise: float = 0.01
  """Uniform per-step noise half-width [m] on the origin feature (mocap)."""
  pos_limit: float = 0.0
  """> 0: one more safety constraint, the root's horizontal distance from the episode
  start (the pinned reference start, ``global_pos_target=start``) at most ``pos_limit``
  [m]: ``h = (d - pos_limit) / pos_h_scale`` clipped below at ``pos_h_floor``. Unlike the
  position reward it binds at every budget, including the high ones where the cost
  branch is slack."""
  pos_h_scale: float = 0.2
  pos_h_floor: float = -0.25

  # Settings of features this release does not have; runs that saved them still load.
  RETIRED: ClassVar[dict] = {"lin_speed_limit": None, "ang_speed_limit": None}


SIM2REAL = {
  "global_pos_target": "start",
  "global_pos_std": 1.0,
  "origin_obs": 1,
  "pos_limit": 1.0,
}
"""The hardware runs' changes to :class:`EFHumanoidCfg` (``--sim2real``): track in
place, see the start point, keep within 1 m of it."""


def cfg_from_json(cls, path: str | Path):
  """A run's saved config (``efppo.json``, ``ball.json``, ``ground_stick.json``) as
  ``cls``. Keys in ``cls.RETIRED`` are settings of dropped features: skipped if they
  hold the one value this code implements (None: any value), an error otherwise."""
  d = json.loads(Path(path).read_text())
  known = {f.name for f in fields(cls)}
  retired = getattr(cls, "RETIRED", {})
  for k in [k for k in d if k not in known]:
    if k not in retired:
      raise ValueError(f"{path}: unknown setting {k!r} for {cls.__name__}")
    if retired[k] is not None and d[k] != retired[k]:
      raise ValueError(f"{path}: {k}={d[k]!r} is not supported (only {retired[k]!r})")
    del d[k]
  return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


@dataclass
class SuperSafeRunnerCfg(SuperMimicRunnerCfg):
  """SuperMimic's runner config plus the state estimator of the proprioceptive actor."""

  estimator: bool = False
  est_hidden_dims: tuple[int, ...] = (512, 512)
  est_raw_frames: int = 2
  """Raw sensor frames the decoder sees next to the state estimate."""
  est_weight: float = 1.0
  """Weight of the estimator loss in the actor update."""


def fetch_run_config(
  cfg_run: str | None = None, cfg_file: str | None = None
) -> dict[str, Any]:
  """A reference run's config (a JSON dump of ``wandb run.config``): the W&B run
  ``cfg_run`` if given, else the local file ``cfg_file`` (default:
  ``configs/supersafe_base.json``)."""
  if cfg_run:
    import wandb

    return dict(wandb.Api().run(cfg_run).config)
  return json.loads(Path(cfg_file or DEFAULT_CFG_FILE).read_text())


def load_runner_cfg(run_config: dict[str, Any]) -> SuperSafeRunnerCfg:
  """SuperMimic's ``load_runner_cfg``, with the estimator settings at their defaults
  unless the run saved them."""
  base = load_supermimic_cfg(run_config)
  own = {f.name for f in fields(SuperSafeRunnerCfg)} - {
    f.name for f in fields(SuperMimicRunnerCfg)
  }
  extra = {
    k: tuple(v) if isinstance(v, list) else v
    for k, v in run_config["runner_cfg"].items()
    if k in own
  }
  return SuperSafeRunnerCfg(
    **{f.name: getattr(base, f.name) for f in fields(base)}, **extra
  )
