"""Epigraph-form returns of SuperSafe.

The inner problem of the epigraph form (EFPPO, So & Fan, RSS 2023) is

    V(x0, z0) = min_pi max( max_k (discounted) h(x_k),  sum_k gamma^k l(x_k) - z0 )

SuperSafe minimizes it the SuperMimic way: the deterministic,
budget-conditioned policy is rolled out through the world model and the
objective is backpropagated through time (``ef_objective``); the max picks
which branch (safety or cost) receives the gradient. The budget-conditioned
critics are fit to lambda-returns of the imagined rollout (``ef_lambda_returns``).

Value recursions (EFPPO reference implementation, ``compute_efocp_gae``), with
``l_t = l(x_{t+1})``, ``h_t = h(x_{t+1})`` and ``z_{t+1} = (z_t - l_t)/gamma``:

    Vl(x_t, z_t)   = l_t + gamma Vl(x_{t+1}, z_{t+1})
    Vh_i(x_t, z_t) = max(h_{t,i}, (1-gamma) max_j h_{t,j} + gamma Vh_i(x_{t+1}, z_{t+1}))
    V(x_t, z_t)    = max(max_i Vh_i(x_t, z_t), Vl(x_t, z_t) - z_t)
"""

from __future__ import annotations

import torch


def ef_objective(
  ls: list[torch.Tensor],
  hs: list[torch.Tensor],
  gamma: float,
  vl_last: torch.Tensor | float = 0.0,
  vh_last: torch.Tensor | None = None,
  dones: list[torch.Tensor] | None = None,
  vl_dead: float = 0.0,
  h_dead: float = 0.0,
  gamma_h: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Differentiable cost and constraint returns of one rollout at ``t = 0``.

  ``ls[t]`` (B,) and ``hs[t]`` (B, nh) are scored on ``x_{t+1}``.
  ``vl_last``/``vh_last`` bootstrap the values at ``x_H``; without
  ``vh_last`` the constraint return is the discounted max over the window.
  ``dones[t]`` (B,), when given, is the (soft) probability that the transition
  into ``x_{t+1}`` terminates; a terminated rollout continues in an absorbing
  state with cost value ``vl_dead`` and constraint value ``h_dead``.
  ``gamma_h`` (default ``gamma``) discounts the constraint recursion only.
  Returns ``(Gl (B,), Gh (B, nh))``.
  """
  gh_ = gamma if gamma_h is None else gamma_h
  gl = vl_last
  gh = vh_last
  for t in reversed(range(len(ls))):
    h, hmax = hs[t], hs[t].amax(-1, keepdim=True)
    if dones is None:
      gl = ls[t] + gamma * gl
      gh = h if gh is None else torch.maximum(h, (1 - gh_) * hmax + gh_ * gh)
      continue
    p = dones[t]
    gl = ls[t] + gamma * ((1 - p) * gl + p * vl_dead)
    nxt = h if gh is None else gh
    nxt = (1 - p.unsqueeze(-1)) * nxt + p.unsqueeze(-1) * h_dead
    gh = torch.maximum(h, (1 - gh_) * hmax + gh_ * nxt)
  return gl, gh


@torch.no_grad()
def ef_lambda_returns(
  ls: torch.Tensor,
  hs: torch.Tensor,
  vls: torch.Tensor,
  vhs: torch.Tensor,
  gamma: float,
  lam: float,
  dones: torch.Tensor | None = None,
  vl_dead: float = 0.0,
  h_dead: float = 0.0,
  gamma_h: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Lambda-returns of the cost and constraint values, time-major.

  ``ls`` (T, B), ``hs`` (T, B, nh); ``vls`` (T+1, B), ``vhs`` (T+1, B, nh) are
  the critic values at ``x_0 .. x_T``. Lambda mixes the critic and the
  recursive target inside each backup:
  ``R_t = B_t((1 - lam) V_{t+1} + lam R_{t+1})``, ``R_T = V_T``.
  ``dones`` (T, B), when given, terminates into the absorbing state of
  :func:`ef_objective`.
  """
  gh_ = gamma if gamma_h is None else gamma_h
  T = ls.shape[0]
  rl = torch.empty_like(vls[:-1])
  rh = torch.empty_like(vhs[:-1])
  next_rl, next_rh = vls[-1], vhs[-1]
  for t in reversed(range(T)):
    mixed_l = (1 - lam) * vls[t + 1] + lam * next_rl
    mixed_h = (1 - lam) * vhs[t + 1] + lam * next_rh
    if dones is not None:
      p = dones[t]
      mixed_l = (1 - p) * mixed_l + p * vl_dead
      mixed_h = (1 - p.unsqueeze(-1)) * mixed_h + p.unsqueeze(-1) * h_dead
    hmax = hs[t].amax(-1, keepdim=True)
    next_rl = ls[t] + gamma * mixed_l
    next_rh = torch.maximum(hs[t], (1 - gh_) * hmax + gh_ * mixed_h)
    rl[t], rh[t] = next_rl, next_rh
  return rl, rh
