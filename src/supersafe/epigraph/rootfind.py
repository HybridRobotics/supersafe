"""Outer problem of the epigraph form: the budget ``z*(x)``.

Two definitions are provided:

* :func:`solve_z_star` with ``critic.constraint_value``: the EFPPO reference
  implementation's ``Rootfinder``,
  ``z*(x) = min { z : max_i Vh_i(x, z) <= level }``, the smallest budget whose
  policy is safe (``z_min`` where the cost-greedy policy is already safe).
* :func:`solve_epigraph_z_star`: the paper's outer problem (Eq. 14),
  ``z*(x) = min { z : V(x, z) <= 0 }`` with
  ``V = max(max_i Vh_i(x, z) - level, Vl(x, z) - z)``. Here ``z*`` is the
  constrained optimal cost-to-go. The safety branch keeps the reference's
  ``level`` margin: with the discounted ``Vh``, ``Vh <= 0`` only certifies a
  limited lookahead.

States with no feasible budget in ``[z_min, z_max]`` lie outside the learned
safe set; they get ``z_max``. A coarse grid brackets the first feasible budget
(robust to a non-monotone value) and bisection refines it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch


class ZStar(NamedTuple):
  z_star: torch.Tensor  # (B,) smallest safe budget (z_max where infeasible)
  feasible: torch.Tensor  # (B,) bool: some budget in range is safe
  min_value: torch.Tensor  # (B,) min over the z grid of the root-finding value
  z_argmin: torch.Tensor  # (B,) grid budget with the smallest value (least violation)


@torch.no_grad()
def solve_z_star(
  constraint_value: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
  x: torch.Tensor,
  z_min: float,
  z_max: float,
  level: float,
  num_grid: int = 33,
  bisect_iters: int = 12,
) -> ZStar:
  """Batched ``z*`` for states ``x`` (B, nx) given ``constraint_value(x, z)``."""
  B = x.shape[0]
  zs = torch.linspace(z_min, z_max, num_grid, device=x.device)
  x_rep = x.unsqueeze(1).expand(B, num_grid, x.shape[-1]).reshape(B * num_grid, -1)
  vh = constraint_value(x_rep, zs.repeat(B)).view(B, num_grid)
  safe = vh <= level
  feasible = safe.any(-1)
  first = safe.int().argmax(-1)  # first safe grid budget (0 if none)
  hi = zs[first]
  lo = zs[(first - 1).clamp(min=0)]
  for _ in range(bisect_iters):
    mid = 0.5 * (lo + hi)
    mid_safe = constraint_value(x, mid) <= level
    hi = torch.where(mid_safe, mid, hi)
    lo = torch.where(mid_safe, lo, mid)
  z_star = torch.where(first == 0, torch.full_like(hi, z_min), hi)
  z_star = torch.where(feasible, z_star, torch.full_like(hi, z_max))
  return ZStar(z_star, feasible, vh.amin(-1), zs[vh.argmin(-1)])


def epigraph_value_fn(
  critic, level: float
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
  """``(x, z) -> max(max_i Vh_i(x, z) - level, Vl(x, z) - z)`` for ``critic``
  (an :class:`~supersafe.epigraph.networks.EFCritic`)."""

  def value(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    vl, vh = critic.values(x, z)
    return torch.maximum(vh.amax(-1) - level, vl - z)

  return value


@torch.no_grad()
def solve_epigraph_z_star(
  critic,
  x: torch.Tensor,
  z_min: float,
  z_max: float,
  level: float,
  num_grid: int = 33,
  bisect_iters: int = 12,
) -> ZStar:
  """The paper's outer problem: ``z*(x) = min { z : V(x, z) <= 0 }``."""
  return solve_z_star(
    epigraph_value_fn(critic, level), x, z_min, z_max, 0.0, num_grid, bisect_iters
  )
