"""The inner solver registry and scenario lookup."""

import json
from dataclasses import asdict

import pytest

from supersafe.obstacles.ball import BallCfg
from supersafe.obstacles.ground_stick import GroundStickCfg
from supersafe.solver import (
  INNER_SOLVERS,
  SuperMimicInnerSolver,
  load_scenario_cfg,
  register_inner_solver,
  scenario_of_run,
)


def test_register_an_ablation():
  @register_inner_solver("test_ablation")
  class Ablation(SuperMimicInnerSolver):
    pass

  try:
    assert INNER_SOLVERS["test_ablation"] is Ablation
    assert SuperMimicInnerSolver.name == "supermimic"
  finally:
    del INNER_SOLVERS["test_ablation"]


@pytest.mark.parametrize(
  "cls, file",
  [
    (BallCfg, "ball.json"),
    (GroundStickCfg, "ground_stick.json"),
  ],
)
def test_scenario_is_read_from_the_run(tmp_path, cls, file):
  (tmp_path / file).write_text(json.dumps(asdict(cls(follow_tau=0.5))))
  assert scenario_of_run(tmp_path).cfg_cls is cls
  assert load_scenario_cfg(tmp_path) == cls(follow_tau=0.5)


def test_not_a_run_directory(tmp_path):
  with pytest.raises(FileNotFoundError, match="ball.json"):
    scenario_of_run(tmp_path)
