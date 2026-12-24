"""origin_obs (the episode's start point as an actor input) and the root-position
reward width (global_pos_std)."""

from __future__ import annotations

import math

import torch
from supermimic.utils.maxcoord_reward import maxcoord_wm_reward

from supersafe.inner.networks import EFMultiEncoderAE
from supersafe.inner.representation import widen_root_pos_reward
from supersafe.inner.start_point import (
  origin_features,
  position_constraint,
  sample_origin_bias,
)
from tests.conftest import (
  ACTION_DIM,
  LATENT_DIM,
  OBS_DIM,
  make_actor_obs,
  make_actor_specs,
)


def _yaw_quat(yaw: float) -> torch.Tensor:  # wxyz
  return torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])


class TestOriginFeatures:
  def test_start_ahead_in_root_frame(self):
    root = torch.tensor([[0.0, 0.0, 0.8]])
    f = origin_features(torch.tensor([[1.0, 0.0]]), root, _yaw_quat(0.0), noise=0.0)
    assert torch.allclose(f, torch.tensor([[1.0, 0.0]]), atol=1e-6)

  def test_turned_robot_sees_start_on_its_right(self):
    root = torch.tensor([[0.0, 0.0, 0.8]])
    f = origin_features(
      torch.tensor([[1.0, 0.0]]), root, _yaw_quat(math.pi / 2), noise=0.0
    )
    assert torch.allclose(f, torch.tensor([[0.0, -1.0]]), atol=1e-6)

  def test_relative_to_root_position(self):
    root = torch.tensor([[2.0, 3.0, 0.7]])
    f = origin_features(torch.tensor([[2.5, 2.0]]), root, _yaw_quat(0.0), noise=0.0)
    assert torch.allclose(f, torch.tensor([[0.5, -1.0]]), atol=1e-6)

  def test_noise_bounded(self):
    root = torch.zeros(1000, 3)
    q = _yaw_quat(0.0).expand(1000, 4)
    f = origin_features(torch.zeros(1000, 2), root, q, noise=0.01)
    assert f.abs().max() <= 0.01 + 1e-7
    assert f.abs().max() > 0.005

  def test_gradient_reaches_root_pose(self):
    root = torch.tensor([[0.3, -0.2, 0.8]], requires_grad=True)
    q = _yaw_quat(0.4).requires_grad_(True)
    origin_features(torch.zeros(1, 2), root, q, noise=0.01).sum().backward()
    assert root.grad is not None and root.grad[:, :2].abs().sum() > 0
    assert q.grad is not None and q.grad.abs().sum() > 0

  def test_bias_inside_disk(self):
    b = sample_origin_bias(20000, 0.5, "cpu")
    r = b.norm(dim=-1)
    assert r.max() <= 0.5 + 1e-6
    # uniform on the disk: half the points within radius 0.5 / sqrt(2)
    assert abs((r < 0.5 / math.sqrt(2)).float().mean().item() - 0.5) < 0.02


def _actor(origin_dim: int) -> EFMultiEncoderAE:
  return EFMultiEncoderAE(
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    task_specs=make_actor_specs(),
    slot_mix={"motion": 1.0},
    latent_dim=LATENT_DIM,
    hidden_dims=(32, 32),
    latent_bc_weight=1.0,
    history_length=2,
    nz_enc=8,
    z_mean=2.5,
    z_scale=1.5,
    extra_key="ball",
    extra_dim=6,
    origin_dim=origin_dim,
  )


def _obs(batch: int) -> object:
  td = make_actor_obs(batch, history_length=2)
  td["budget"] = torch.rand(batch)
  td["ball"] = torch.randn(batch, 6)
  td["origin"] = torch.randn(batch, 2)
  return td


class TestActorOriginInput:
  def test_feature_width(self):
    td = _obs(4)
    assert (
      _actor(2).obs_features(td).shape[1] == _actor(0).obs_features(td).shape[1] + 2
    )

  def test_action_depends_on_origin(self):
    torch.manual_seed(0)
    actor = _actor(2)
    td = _obs(4)
    a0 = actor(td)
    td["origin"] = td["origin"] + 1.0
    assert not torch.allclose(a0, actor(td))

  def test_without_origin_ignores_key(self):
    torch.manual_seed(0)
    actor = _actor(0)
    td = _obs(4)
    a0 = actor(td)
    td["origin"] = td["origin"] + 1.0
    assert torch.allclose(a0, actor(td))


class TestRootPosStd:
  def _reward(self, err: float, std: float) -> float:
    B = 2
    pos = torch.zeros(1, B, 3)
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, B, 4)
    aux = torch.cat([torch.tensor([[err, 0.0, 0.0]]), quat[:, 0]], -1)
    # rep_state of a robot whose bodies all sit at the root, at rest
    rep = torch.zeros(1, 15 * B + 4)
    rep[:, 3 * B : 9 * B] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(B)
    rep[:, 15 * B] = 0.0
    rep[:, 15 * B + 3] = 1.0
    target_pos = pos.clone()
    r = maxcoord_wm_reward(
      aux,
      rep,
      torch.zeros(1, 58),
      torch.zeros(1, 29),
      torch.zeros(1, 29),
      target_pos,
      quat,
      torch.zeros(1, B, 3),
      torch.zeros(1, B, 3),
      torch.tensor([[-1.0, 1.0]]).expand(29, 2),
      dt=1.0,
    )
    return float(widen_root_pos_reward(r, aux, rep, target_pos[:, 0], B, std, dt=1.0))

  def test_wider_kernel_keeps_reward_at_half_metre(self):
    # The root term alone moves: 0.5 * (exp(-0.25/1) - exp(-0.25/0.09)).
    diff = self._reward(0.5, 1.0) - self._reward(0.5, 0.3)
    expected = 0.5 * (math.exp(-0.25) - math.exp(-0.25 / 0.09))
    assert abs(diff - expected) < 1e-4


class TestPositionConstraint:
  def test_sign_and_floor(self):
    start = torch.zeros(3, 2)
    root = torch.tensor([[0.5, 0.0], [1.0, 0.0], [1.4, 0.0]])
    h = position_constraint(root, start, limit=1.0, scale=0.2, floor=-0.25)[:, 0]
    assert torch.allclose(h, torch.tensor([-0.25, 0.0, 2.0]), atol=1e-4)

  def test_gradient_points_back_to_start(self):
    root = torch.tensor([[1.2, 0.3]], requires_grad=True)
    position_constraint(root, torch.zeros(1, 2), 1.0, 0.2, -0.25).sum().backward()
    # increasing h = moving away; the gradient is along the outward direction
    assert (root.grad * root.detach()).sum() > 0
