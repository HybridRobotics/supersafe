"""The two levels of the epigraph form as one interface.

Inner problem: for every budget ``z``, a policy ``pi(o, z)`` and its values ``Vl(x, z)``
and ``Vh_i(x, z)``. An :class:`InnerSolver` trains them. Outer problem: the smallest safe
budget ``z*(x)``, from the critic alone, by
:func:`~supersafe.epigraph.rootfind.solve_epigraph_z_star`::

  solver = SuperMimicInnerSolver(env, cfg, ef, BallCfg(), device="cuda:0")
  solver.train()
  z = solve_epigraph_z_star(solver.critic, x, ef.z_min, ef.z_max, level).z_star
  obs["budget"] = z
  action = solver.actor(obs)

To ablate the inner solver, change the learner and register the result; training
(``--inner-solver``), distillation, evaluation and export then work with it::

  @register_inner_solver("my_solver")
  class MySolver(SuperMimicInnerSolver):
    learner_cls = MyLearner  # the interface of EFHumanoidPolicyLearner
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import torch
import torch.nn as nn

from supersafe.config import EFHumanoidCfg, SuperSafeRunnerCfg, cfg_from_json
from supersafe.inner.learner import EFHumanoidPolicyLearner
from supersafe.inner.runner import SuperSafeRunner
from supersafe.obstacles.ball import BallCfg, EFBallRunner
from supersafe.obstacles.ground_stick import EFGroundStickRunner, GroundStickCfg

TASK = "SuperMimic-MaxCoord-G1"


class EpigraphCritic(Protocol):
  """What the outer problem needs from the inner one."""

  def values(
    self, x: torch.Tensor, z: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Vl (B,), Vh (B, nh))`` of states ``x`` (B, nx) under budgets ``z`` (B,)."""
    ...

  def constraint_value(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """``max_i Vh_i`` (B,)."""
    ...


class InnerSolver(Protocol):
  """Trains the budget-conditioned policy and critics on one scenario."""

  ef: EFHumanoidCfg
  runner: SuperSafeRunner
  """The simulator side: scenario state, observations, critic inputs."""

  @property
  def actor(self) -> nn.Module:
    """``obs_td -> action``; reads the budget from ``obs_td["budget"]``."""
    ...

  @property
  def critic(self) -> EpigraphCritic: ...

  def train(self) -> None: ...

  def load(self, run_dir: str | Path) -> None:
    """Load the world model, actor and critic of a run directory."""
    ...


class Scenario(NamedTuple):
  cfg_cls: type
  runner_cls: type[SuperSafeRunner]
  cfg_arg: str
  file: str
  """The scenario config in the run directory; also identifies the scenario."""


SCENARIOS = {
  "ball": Scenario(BallCfg, EFBallRunner, "ball_cfg", "ball.json"),
  "ground_stick": Scenario(
    GroundStickCfg, EFGroundStickRunner, "stick_cfg", "ground_stick.json"
  ),
}


def scenario_of_run(run_dir: str | Path) -> Scenario:
  for scenario in SCENARIOS.values():
    if (Path(run_dir) / scenario.file).exists():
      return scenario
  files = " or ".join(s.file for s in SCENARIOS.values())
  raise FileNotFoundError(f"{run_dir}: no {files} (not a SuperSafe run dir)")


def load_scenario_cfg(run_dir: str | Path, override: str | None = None) -> Any:
  """The run's scenario config, or the one in the file ``override``."""
  scenario = scenario_of_run(run_dir)
  return cfg_from_json(
    scenario.cfg_cls, Path(override or Path(run_dir) / scenario.file)
  )


INNER_SOLVERS: dict[str, type[InnerSolver]] = {}


def register_inner_solver(name: str) -> Callable[[type], type]:
  def add(cls: type) -> type:
    cls.name = name
    INNER_SOLVERS[name] = cls
    return cls

  return add


@register_inner_solver("supermimic")
class SuperMimicInnerSolver:
  """The paper's inner solver: the epigraph objective backpropagated through
  SuperMimic's differentiable world model, inside SuperMimic's training loop."""

  name: str
  learner_cls: type[EFHumanoidPolicyLearner] = EFHumanoidPolicyLearner

  def __init__(
    self,
    env: Any,
    cfg: SuperSafeRunnerCfg,
    ef: EFHumanoidCfg,
    scenario_cfg: Any,
    device: str = "cuda:0",
  ) -> None:
    scenario = next(s for s in SCENARIOS.values() if type(scenario_cfg) is s.cfg_cls)
    self.ef = ef
    self.runner = scenario.runner_cls(
      env=env,
      cfg=cfg,
      task_id=TASK,
      ef=ef,
      device=device,
      learner_cls=self.learner_cls,
      solver_name=self.name,
      **{scenario.cfg_arg: scenario_cfg},
    )

  @property
  def actor(self) -> nn.Module:
    return self.runner.policy_learner.actor

  @property
  def critic(self) -> EpigraphCritic:
    return self.runner.policy_learner.critic

  def train(self) -> None:
    self.runner.run()

  def load(self, run_dir: str | Path) -> None:
    d, device = Path(run_dir), self.runner.device
    self.runner._wm.load_bundle(torch.load(d / "world_model.pt", map_location=device))
    learner = self.runner.policy_learner
    learner.actor.load_state_dict(torch.load(d / "actor.pt", map_location=device))
    learner.critic.load_state_dict(torch.load(d / "critic.pt", map_location=device))
