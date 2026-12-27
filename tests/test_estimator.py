"""The state estimator of the proprioceptive actor."""

import pytest
import torch
from supermimic.representations import GenCoordRepresentation

from supersafe.config import (
  SuperSafeRunnerCfg,
  fetch_run_config,
  load_runner_cfg,
)
from supersafe.inner.networks import EFMultiEncoderAE
from supersafe.inner.representation import estimator_weights
from tests.conftest import (
  ACTION_DIM,
  LATENT_DIM,
  OBS_DIM,
  make_actor_obs,
  make_actor_specs,
)

NZ, EST = 8, 7


def _actor(raw: int) -> EFMultiEncoderAE:
  return EFMultiEncoderAE(
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    task_specs=make_actor_specs(),
    slot_mix={"motion": 0.5, "velocity": 0.5},
    latent_dim=LATENT_DIM,
    hidden_dims=(32, 32),
    latent_bc_weight=1.0,
    history_length=4,
    nz_enc=NZ,
    z_mean=2.5,
    z_scale=1.5,
    est_state_dim=EST,
    est_hidden_dims=(16,),
    est_raw_frames=raw,
  )


def _obs(batch: int):
  td = make_actor_obs(batch, history_length=4)
  td["budget"] = torch.rand(batch)
  return td


@pytest.mark.parametrize("raw", [0, 2, 4])
def test_decoder_sees_the_estimate_and_raw_frames(raw):
  """raw=0 must feed the decoder ZERO raw frames (a -0 slice would feed all)."""
  actor = _actor(raw)
  first = next(m for m in actor.decoder if isinstance(m, torch.nn.Linear))
  assert first.in_features == LATENT_DIM + EST + raw * OBS_DIM + NZ
  assert actor(_obs(8)).shape == (8, ACTION_DIM)


def test_actions_do_not_train_the_estimator():
  actor = _actor(2)
  actor(_obs(4)).sum().backward()
  assert all(p.grad is None for p in actor.estimator.parameters())
  assert any(p.grad is not None for p in actor.decoder.parameters())


def test_weights_match_bryson_pattern():
  n = 29
  rep = GenCoordRepresentation(n, torch.zeros(n))
  w = estimator_weights(rep, "cpu")
  assert w.numel() == rep.rep_state_dim
  assert torch.equal(w[:4], torch.full((4,), 100.0))  # z, g_b
  assert torch.equal(w[4:7], torch.ones(3))  # v_b
  assert torch.allclose(w[7:10], torch.full((3,), 1.0 / 3.14**2))  # w_b
  assert torch.equal(w[10 : 10 + n], torch.full((n,), 100.0))
  assert torch.allclose(w[10 + n :], torch.full((n,), 1.0 / 3.14**2))


def test_runner_cfg_keeps_the_reference_run_and_adds_the_estimator():
  raw = fetch_run_config()
  cfg = load_runner_cfg(raw)
  assert type(cfg) is SuperSafeRunnerCfg
  assert cfg.wm.horizon == raw["runner_cfg"]["wm"]["horizon"]
  assert cfg.policy.gamma == raw["runner_cfg"]["policy"]["gamma"]
  assert not cfg.estimator
  raw["runner_cfg"]["est_hidden_dims"] = [64, 32]
  assert load_runner_cfg(raw).est_hidden_dims == (64, 32)
