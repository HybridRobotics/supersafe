"""Ground stick scenario: geometry, sweeps, constraint, features."""

import pytest
import torch

from supersafe.obstacles.ground_stick import (
  GroundStickCfg,
  critic_extra_dim,
  critic_features,
  line_features,
  sample_stick,
  segment_distance,
  stick_constraint,
  stick_step,
)

DT = 0.02


def _pelvis(n: int, z: float = 0.76) -> torch.Tensor:
  return torch.tensor([[0.3, -0.2, z]]).repeat(n, 1)


def test_segment_distance():
  a = torch.tensor([[0.0, 0.0, 0.0]])
  b = torch.tensor([[1.0, 0.0, 0.0]])
  pts = torch.tensor([[[0.5, 0.3, 0.0], [-0.4, 0.0, 0.3], [1.2, 0.0, 0.0]]])
  d = segment_distance(pts, a, b)
  assert torch.allclose(d, torch.tensor([[0.3, 0.5, 0.2]]), atol=1e-4)


def test_constraint_is_positive_inside_a_corridor():
  cfg = GroundStickCfg()
  seg = torch.tensor([[0.0, -10.0, 0.05, 0.0, 10.0, 0.05]])  # on the ground, 5 cm up
  sole = torch.tensor([[[0.0, 0.0, 0.03]]])
  lifted = torch.tensor([[[0.0, 0.0, 0.40]]])
  radii = torch.tensor([0.10])
  assert stick_constraint(cfg, sole, seg, radii).item() > 0
  assert stick_constraint(cfg, lifted, seg, radii).item() < 0


def test_sweeps_launch_pass_under_the_pelvis_and_end():
  """Every env sweeps within a period; a sweep passes under the pelvis and ends
  ``exit_dist`` past it; the stick stays on the ground at its drawn height."""
  torch.manual_seed(3)
  cfg = GroundStickCfg()
  n = 512
  pelvis = _pelvis(n)
  s = sample_stick(cfg, pelvis)
  launched = torch.zeros(n, dtype=torch.bool)
  ended = torch.zeros(n, dtype=torch.bool)
  closest = torch.full((n,), 9.0)
  for _ in range(400):
    prev = s["striking"] > 0.5
    s = stick_step(cfg, s, pelvis, DT)
    now = s["striking"] > 0.5
    seg = s["hist"][:, 0]
    assert (seg[:, 2] >= cfg.height_min - 1e-6).all()
    assert (seg[:, 2] <= cfg.height_max + 1e-6).all()
    assert torch.allclose(seg[:, 2], seg[:, 5])
    d = segment_distance(
      torch.cat([pelvis[:, :2], seg[:, 2:3]], -1).unsqueeze(1), seg[:, :3], seg[:, 3:]
    )[:, 0]
    closest = torch.where(now & ~ended, torch.minimum(closest, d), closest)
    ended |= launched & prev & ~now
    launched |= now & ~prev
  assert launched.all() and ended.float().mean() > 0.95
  assert closest[ended].max() < 0.1  # the sweep passes under the pelvis


def test_line_features_do_not_depend_on_the_ends_order():
  torch.manual_seed(4)
  seg = torch.randn(16, 10, 6)
  swapped = torch.cat([seg[..., 3:], seg[..., :3]], -1)
  root = torch.randn(16, 3)
  quat = torch.nn.functional.normalize(torch.randn(16, 4), dim=-1)
  a, b = line_features(seg, root, quat), line_features(swapped, root, quat)
  assert a.shape == (16, 10 * 5)
  assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("follow_tau", [0.0, 0.25])
def test_critic_feature_size_matches_the_declared_dim(follow_tau):
  cfg = GroundStickCfg(follow_tau=follow_tau)
  pelvis = _pelvis(8)
  s = sample_stick(cfg, pelvis)
  quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(8, 1)
  assert critic_features(cfg, s, pelvis, quat, DT).shape == (8, critic_extra_dim(cfg))
