"""Ball scenario: pelvis-referenced heights, the floor, the throw."""

import torch

from supersafe.obstacles.ball import BallCfg, ball_step, sample_ball, strike_active

DT = 0.02


def _roll(cfg: BallCfg, pelvis: torch.Tensor, steps: int):
  torch.manual_seed(0)
  ball = sample_ball(cfg, pelvis)
  zs, launches = [ball["hist"][:, 0, 2]], []
  for _ in range(steps):
    prev = strike_active(cfg, ball)
    ball = ball_step(cfg, ball, pelvis, DT)
    zs.append(ball["hist"][:, 0, 2])
    launches.append(strike_active(cfg, ball) & ~prev)
  return torch.stack(zs), torch.stack(launches), ball


def test_orbit_height_is_an_offset_from_the_pelvis():
  cfg = BallCfg(orbit_height_min=0.2, orbit_height_max=0.5)
  pelvis = torch.tensor([[0.0, 0.0, 0.75]]).repeat(256, 1)
  ball = sample_ball(cfg, pelvis)
  z = ball["hist"][:, 0, 2]
  assert torch.allclose(z, 0.75 + ball["params"][:, 1])


def test_body_ball_spans_floor_to_head_and_stays_above_ground():
  """The paper's ball: pelvis-referenced offsets from the floor to the head for a
  standing pelvis; above the ground (centre >= ball_radius) for a fallen one."""
  cfg = BallCfg()
  standing = torch.tensor([[0.0, 0.0, 0.76]]).repeat(512, 1)
  ball = sample_ball(cfg, standing)
  assert torch.allclose(ball["hist"][:, 0, 2], 0.76 + ball["params"][:, 1])
  zs, launches, _ = _roll(cfg, standing, 600)
  assert zs[0].min() < 0.2 and zs[0].max() > 1.1  # floor level to head level
  assert zs.min() >= cfg.ball_radius - 1e-6
  assert launches.any(0).float().mean() > 0.9  # every env throws within 12 s
  fallen = torch.tensor([[0.0, 0.0, 0.2]]).repeat(512, 1)
  zs, _, _ = _roll(cfg, fallen, 600)
  assert zs.min() >= cfg.ball_radius - 1e-6


def test_throw_is_aimed_at_the_pelvis_plus_the_drawn_offset():
  cfg = BallCfg()
  pelvis = torch.tensor([[0.0, 0.0, 0.75]]).repeat(256, 1)
  torch.manual_seed(1)
  ball = sample_ball(cfg, pelvis)
  ball["clock"] = ball["params"][:, 3] - 0.5 * DT  # launch on the next step
  start = ball["hist"][:, 0].clone()
  ball = ball_step(cfg, ball, pelvis, DT)
  assert strike_active(cfg, ball).all()
  v = ball["svel"]
  assert torch.allclose(v.norm(dim=-1), ball["params"][:, 4], atol=1e-4)
  # The line from the launch point crosses the pelvis axis within the aim band.
  t = -(start[:, :2] * v[:, :2]).sum(-1) / v[:, :2].pow(2).sum(-1)
  z_at_axis = start[:, 2] + t * v[:, 2]
  lo, hi = 0.75 + cfg.aim_height_min, 0.75 + cfg.aim_height_max
  assert z_at_axis.min() >= lo - 1e-4 and z_at_axis.max() <= hi + 1e-4


def test_without_floor_an_offset_below_the_ground_stays_below_it():
  cfg = BallCfg(floor=False, orbit_height_min=-0.9, orbit_height_max=-0.9)
  ball = sample_ball(cfg, torch.tensor([[0.0, 0.0, 0.5]]).repeat(8, 1))
  assert torch.allclose(ball["hist"][:, 0, 2], torch.full((8,), -0.4))
