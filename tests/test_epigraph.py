"""The epigraph form: returns of the inner problem and the outer root finding."""

import pytest
import torch

from supersafe.epigraph.returns import ef_lambda_returns, ef_objective
from supersafe.epigraph.rootfind import solve_epigraph_z_star

GAMMA, GAMMA_H = 0.9, 0.95


def _rollout(T=6, B=5, nh=3):
  torch.manual_seed(0)
  return torch.rand(T, B), torch.randn(T, B, nh), torch.rand(B), torch.randn(B, nh)


def test_undiscounted_objective_is_cost_sum_and_worst_constraint():
  ls, hs, _, _ = _rollout()
  gl, gh = ef_objective(list(ls), list(hs), gamma=1.0)
  assert torch.allclose(gl, ls.sum(0))
  assert torch.allclose(gh, hs.amax(0))


def test_termination_enters_the_absorbing_state():
  ls, hs, vl, vh = _rollout(T=1)
  dones = [torch.ones(ls.shape[1])]
  gl, gh = ef_objective(
    list(ls), list(hs), GAMMA, vl, vh, dones, vl_dead=7.0, h_dead=1.0
  )
  hmax = hs[0].amax(-1, keepdim=True)
  assert torch.allclose(gl, ls[0] + GAMMA * 7.0)
  assert torch.allclose(gh, torch.maximum(hs[0], (1 - GAMMA) * hmax + GAMMA))


def test_max_routes_the_gradient_to_one_branch():
  ls = [torch.tensor([0.5], requires_grad=True)]
  hs = [torch.tensor([[-0.2, 0.3]], requires_grad=True)]
  gl, gh = ef_objective(ls, hs, gamma=1.0)
  for z, unsafe in ((1.0, True), (0.0, False)):  # large budget: safety is active
    grads = torch.autograd.grad(
      torch.maximum(gh.amax(-1), gl - z).sum(),
      [ls[0], hs[0]],
      retain_graph=True,
      allow_unused=True,
    )
    cost_grad, h_grad = (torch.zeros(1) if g is None else g for g in grads)
    assert (cost_grad.abs().sum() == 0) == unsafe
    assert (h_grad.abs().sum() > 0) == unsafe


def test_lambda_one_matches_the_objective():
  """lam = 1 is the full bootstrapped rollout, i.e. ``ef_objective`` from t = 0."""
  ls, hs, vl, vh = _rollout()
  T, B, nh = hs.shape
  dones = torch.rand(T, B) * 0.3
  kw = dict(vl_dead=5.0, h_dead=1.0, gamma_h=GAMMA_H)
  vls = torch.cat([torch.rand(T, B), vl.unsqueeze(0)])
  vhs = torch.cat([torch.randn(T, B, nh), vh.unsqueeze(0)])
  rl, rh = ef_lambda_returns(ls, hs, vls, vhs, GAMMA, 1.0, dones, **kw)
  gl, gh = ef_objective(list(ls), list(hs), GAMMA, vl, vh, list(dones), **kw)
  assert torch.allclose(rl[0], gl) and torch.allclose(rh[0], gh)


def test_lambda_zero_is_the_one_step_backup():
  ls, hs, _, _ = _rollout()
  T, B, nh = hs.shape
  vls, vhs = torch.rand(T + 1, B), torch.randn(T + 1, B, nh)
  rl, rh = ef_lambda_returns(ls, hs, vls, vhs, GAMMA, 0.0, gamma_h=GAMMA_H)
  hmax = hs.amax(-1, keepdim=True)
  assert torch.allclose(rl, ls + GAMMA * vls[1:])
  assert torch.allclose(rh, torch.maximum(hs, (1 - GAMMA_H) * hmax + GAMMA_H * vhs[1:]))


class _Critic:
  """Vh_i = x_i - z (safe once z >= max x_i), Vl = c constant."""

  def __init__(self, cost: float) -> None:
    self.cost = cost

  def values(self, x, z):
    return torch.full_like(z, self.cost), x - z.unsqueeze(-1)


@pytest.mark.parametrize("cost", [0.5, 3.0])
@pytest.mark.parametrize("level", [0.0, -0.4])
def test_z_star_is_the_smallest_budget_meeting_both_conditions(cost, level):
  x = torch.tensor([[1.3, 0.2], [2.1, 2.6], [-4.0, -5.0]])
  sol = solve_epigraph_z_star(_Critic(cost), x, 0.0, 5.0, level)
  want = torch.maximum(x.amax(-1) - level, torch.tensor(cost))
  assert sol.feasible.all()
  assert torch.allclose(sol.z_star, want, atol=1e-3)


def test_z_star_is_z_max_outside_the_safe_set():
  sol = solve_epigraph_z_star(_Critic(0.0), torch.tensor([[9.0, 0.0]]), 0.0, 5.0, 0.0)
  assert not sol.feasible.any() and sol.z_star.item() == 5.0
  assert sol.min_value.item() == pytest.approx(4.0)
