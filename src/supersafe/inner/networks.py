"""The budget-conditioned actor and critics on SuperMimic's networks."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from supermimic.models import MultiEncoderAE, _CudaGraphNormalization, build_mlp
from tensordict import TensorDict

from supersafe.epigraph.networks import ZEncoder


class EFMultiEncoderAE(MultiEncoderAE):
  """SuperMimic's actor with the budget as an extra decoder input:
  ``a = dec([enc_task(goal), history, enc_z(z), obstacle, start point])``.

  With ``est_state_dim > 0`` a state estimator reads the sensor history, and the
  decoder sees its estimate plus the last ``est_raw_frames`` raw frames."""

  def __init__(
    self,
    *args: Any,
    action_dim: int,
    hidden_dims: tuple[int, ...],
    nz_enc: int,
    z_mean: float,
    z_scale: float,
    extra_key: str | None = None,
    extra_dim: int = 0,
    origin_dim: int = 0,
    est_state_dim: int = 0,
    est_hidden_dims: tuple[int, ...] = (512, 512),
    est_raw_frames: int = 2,
    **kwargs: Any,
  ) -> None:
    super().__init__(*args, action_dim=action_dim, hidden_dims=hidden_dims, **kwargs)
    del self.decoder  # rebuilt below for the wider input
    self.est_raw_frames = min(est_raw_frames, self.history_length)
    self.estimator: nn.Module | None = None
    self._last_estimate = torch.zeros(0)
    obs_block = self.history_length * self.obs_dim
    if est_state_dim > 0:
      self.estimator = build_mlp(obs_block, est_hidden_dims, output_dim=est_state_dim)
      obs_block = est_state_dim + self.est_raw_frames * self.obs_dim
    self.decoder = build_mlp(
      self.latent_dim + obs_block + nz_enc + extra_dim + origin_dim,
      hidden_dims,
      output_dim=action_dim,
    )
    self.budget_encoder = ZEncoder(nz_enc, z_mean, z_scale)
    self.extra_key = extra_key if extra_dim > 0 else None
    if self.extra_key is not None:
      self.extra_normalizer = _CudaGraphNormalization(extra_dim)
    # origin_obs: the episode's start point in the root frame, ``obs_td["origin"]``.
    self.has_origin = origin_dim > 0
    if self.has_origin:
      self.origin_normalizer = _CudaGraphNormalization(origin_dim)

  def _history_block(self, history: torch.Tensor) -> torch.Tensor:
    """The sensor half of the decoder input: the raw window, or (with the estimator) the
    state estimate plus the last ``est_raw_frames`` raw frames, the estimator
    isolated from the return in both directions."""
    history_n = self.obs_normalizer(history)
    if self.estimator is None:
      return history_n.flatten(start_dim=1)
    # Both detaches are load-bearing: the return gradient must never shape the
    # estimator, and reconstruction must never steer past actions.
    est = self.estimator(history_n.flatten(start_dim=1).detach())
    self._last_estimate = est
    # Explicit start index: -0 would slice the whole window, not none of it.
    recent = history_n[:, self.history_length - self.est_raw_frames :].flatten(
      start_dim=1
    )
    return torch.cat([est.detach(), recent], dim=-1)

  def estimate(self, window: torch.Tensor) -> torch.Tensor:
    """State estimate from a raw sensor window."""
    assert self.estimator is not None
    history_n = self.obs_normalizer(window)
    return self.estimator(history_n.flatten(start_dim=1).detach())

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    slots = self.slot_ranges(obs_td.shape[0])
    enc_outs: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      goal_n = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])
      enc_outs.append(self.encoders[name](goal_n))
    self._aux_loss = self._compute_aux_loss(obs_td, slots)
    latent = torch.cat([self._compute_latent(eo) for eo in enc_outs], dim=0)
    feats = [
      latent,
      self._history_block(obs_td["history"]),
      self.budget_encoder(obs_td["budget"]),
    ]
    if self.extra_key is not None:
      feats.append(self.extra_normalizer(obs_td[self.extra_key]))
    if self.has_origin:
      feats.append(self.origin_normalizer(obs_td["origin"]))
    return self.decoder(torch.cat(feats, -1))

  def obs_features(self, obs_td: TensorDict) -> torch.Tensor:
    """The decoder input without the budget: everything the actor observes."""
    slots = self.slot_ranges(obs_td.shape[0])
    enc_outs: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      goal_n = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])
      enc_outs.append(self.encoders[name](goal_n))
    latent = torch.cat([self._compute_latent(eo) for eo in enc_outs], dim=0)
    feats = [latent, self._history_block(obs_td["history"])]
    if self.extra_key is not None:
      feats.append(self.extra_normalizer(obs_td[self.extra_key]))
    if self.has_origin:
      feats.append(self.origin_normalizer(obs_td["origin"]))
    return torch.cat(feats, -1)

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    super().update_normalization(obs_td)
    if self.extra_key is not None:
      self.extra_normalizer.update(obs_td[self.extra_key])
    if self.has_origin:
      self.origin_normalizer.update(obs_td["origin"])


class EFHumanoidCritic(nn.Module):
  """``Vl(x, z)`` and ``Vh_i(x, z)`` on SuperMimic's privileged critic input."""

  def __init__(
    self,
    critic_dim: int,
    nh: int,
    hidden_dims: tuple[int, ...],
    nz_enc: int,
    z_mean: float,
    z_scale: float,
  ) -> None:
    super().__init__()
    self.zl = ZEncoder(nz_enc, z_mean, z_scale)
    self.zh = ZEncoder(nz_enc, z_mean, z_scale)
    self.vl = build_mlp(critic_dim + nz_enc, hidden_dims, 1)
    self.vh = build_mlp(critic_dim + nz_enc, hidden_dims, nh)

  def values(
    self, x: torch.Tensor, z: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    vl = self.vl(torch.cat([x, self.zl(z)], -1)).squeeze(-1)
    return vl, self.vh(torch.cat([x, self.zh(z)], -1))

  def forward(self, obs_td: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
    return self.values(obs_td["critic"], obs_td["budget"])

  def constraint_value(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return self.vh(torch.cat([x, self.zh(z)], -1)).amax(-1)
