"""Budget networks of SuperSafe.

``ZEncoder`` lifts the cost budget ``z`` for the budget-conditioned actor and
critics (as in the EFPPO reference's ``EFWrapper``: ``z`` is normalized and
passed through its own small ``tanh`` layer). ``ZStudent`` is the deployable
budget: it predicts ``z*(x)`` from the actor's observations.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ZEncoder(nn.Module):
  """``z -> tanh(W (z - z_mean) / z_scale + b)``."""

  def __init__(self, nz: int, z_mean: float, z_scale: float) -> None:
    super().__init__()
    self.z_mean = z_mean
    self.z_scale = z_scale
    self.linear = nn.Linear(1, nz)

  def forward(self, z: torch.Tensor) -> torch.Tensor:
    return torch.tanh(self.linear(((z - self.z_mean) / self.z_scale).unsqueeze(-1)))


class ZStudent(nn.Module):
  """Budget from observations only: ``z(o, level)``.

  Distilled from the privileged ``z*(x)`` root-finding (the teacher) so that
  deployment needs neither the critic nor privileged state. ``o`` is the
  actor's own decoder input without the budget; ``level`` is the root-finding
  level the teacher used, so one network serves several margins.
  """

  def __init__(
    self, in_dim: int, hidden_dims: tuple[int, ...], z_min: float, z_max: float
  ) -> None:
    super().__init__()
    self.z_min, self.z_max = z_min, z_max
    layers: list[nn.Module] = []
    d = in_dim + 1
    for h in hidden_dims:
      layers += [nn.Linear(d, h), nn.ELU()]
      d = h
    layers.append(nn.Linear(d, 1))
    self.net = nn.Sequential(*layers)

  def forward(self, feats: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    level = level.expand(feats.shape[0]) if level.dim() == 0 else level
    out = self.net(torch.cat([feats, level.unsqueeze(-1)], -1)).squeeze(-1)
    return self.z_min + (self.z_max - self.z_min) * torch.sigmoid(out)
