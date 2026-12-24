"""SuperSafe configs: the defaults are the paper's, and saved runs load."""

import json
from dataclasses import asdict

import pytest

from supersafe.config import SIM2REAL, EFHumanoidCfg, cfg_from_json
from supersafe.obstacles.ball import BallCfg
from supersafe.obstacles.ground_stick import GroundStickCfg

# efppo.json of the paper's body ball run (the ground stick's differs in corridors only).
PAPER_EF = {
  "ang_speed_limit": 5.659, "bootstrap": True, "budget_resample_prob": 0.02,
  "corridors": "body16", "critic_hidden_dims": [256, 128], "emphasize_clips": "dance",
  "emphasize_share": 0.2, "gamma_h": 0.998, "global_pos_target": "reference",
  "h_dead": 1.0, "lin_speed_limit": 2.569, "nz_enc": 16, "obs_delay_max": 1,
  "obs_frames": 10, "obs_noise": 0.003, "safe_level": 0.0, "z_max": 5.0,
  "z_mean": 2.5, "z_min": 0.0, "z_scale": 1.5,
}  # fmt: skip
# ball.json of the paper's body ball run.
PAPER_BALL = {
  "aim_height_max": 0.5, "aim_height_min": -0.64, "ball_radius": 0.1,
  "core_radius": 0.16, "floor": True, "follow_tau": 0.25, "h_floor": -0.25,
  "h_scale": 0.2, "height_ref": "pelvis", "history": 5, "limb_radius": 0.1,
  "orbit_height_max": 0.5, "orbit_height_min": -0.64, "orbit_radius_max": 1.6,
  "orbit_radius_min": 1.3, "orbit_rate_max": 1.6, "orbit_rate_min": 0.6,
  "orbit_speed": 2.0, "strike_duration": 0.4, "strike_exit_dist": 1.1,
  "strike_max_time": 3.0, "strike_mode": "ballistic", "strike_period_max": 4.0,
  "strike_period_min": 2.5, "strike_speed_fixed": 0.0, "strike_speed_max": 4.0,
  "strike_speed_min": 1.5, "train_margin": 0.04,
}  # fmt: skip
# ground_stick.json of the paper's ground stick run.
PAPER_GSTICK = {
  "stick_radius": 0.03, "core_radius": 0.16, "limb_radius": 0.1, "h_scale": 0.2,
  "h_floor": -0.25, "history": 5, "length": 20.0, "height_min": 0.03,
  "height_max": 0.08, "start_dist": 3.0, "exit_dist": 1.5, "follow_tau": 0.25,
  "strike_period_min": 2.5, "strike_period_max": 4.0, "strike_speed_min": 2.0,
  "strike_speed_max": 5.0, "strike_speed_fixed": 0.0, "train_margin": 0.04,
  "pivot_dist_min": 0.0, "pivot_dist_max": 0.0,
}  # fmt: skip


def _load(tmp_path, cls, d):
  p = tmp_path / "cfg.json"
  p.write_text(json.dumps(d))
  return cfg_from_json(cls, p)


@pytest.mark.parametrize(
  "cls, saved",
  [(EFHumanoidCfg, PAPER_EF), (BallCfg, PAPER_BALL), (GroundStickCfg, PAPER_GSTICK)],
)
def test_defaults_are_the_paper_runs(tmp_path, cls, saved):
  assert _load(tmp_path, cls, saved) == cls()


def test_sim2real_matches_the_hardware_runs():
  ef = EFHumanoidCfg(**SIM2REAL)
  assert (ef.global_pos_target, ef.global_pos_std) == ("start", 1.0)
  assert (ef.origin_obs, ef.origin_bias, ef.origin_noise) == (1, 0.5, 0.01)
  assert (ef.pos_limit, ef.pos_h_scale, ef.pos_h_floor) == (1.0, 0.2, -0.25)


def test_dropped_modes_and_unknown_settings_are_errors(tmp_path):
  with pytest.raises(ValueError, match="strike_mode"):
    _load(tmp_path, BallCfg, PAPER_BALL | {"strike_mode": "homing"})
  with pytest.raises(ValueError, match="height_ref"):
    _load(tmp_path, BallCfg, PAPER_BALL | {"height_ref": "ground"})
  with pytest.raises(ValueError, match="unknown"):
    _load(tmp_path, EFHumanoidCfg, PAPER_EF | {"zo_sigma": 0.1})


def test_saved_configs_round_trip(tmp_path):
  for cls in (EFHumanoidCfg, BallCfg, GroundStickCfg):
    assert _load(tmp_path, cls, asdict(cls())) == cls()
