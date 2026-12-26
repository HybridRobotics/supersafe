# SuperSafe

[![arXiv](https://img.shields.io/badge/arXiv-2612.22962-b31b1b.svg)](https://arxiv.org/abs/2612.22962)
[![Project page](https://img.shields.io/badge/project-page-1f6feb.svg)](https://supersafe-humanoid.github.io/)
[![Python](https://img.shields.io/badge/python-3.13-3776ab.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

SuperSafe makes a humanoid whole-body motion tracker safe with constrained reinforcement learning:
the Unitree G1 keeps tracking a motion clip while it dodges a thrown ball or a stick sliding along the
ground.

This repository contains only SuperSafe. The motion tracking environment, world model and base
learner come from [SuperMimic](https://github.com/HybridRobotics/supermimic), and the simulation from
[mjlab](https://github.com/HybridRobotics/mjlab_research). Both are installed as dependencies.

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone and install. This also installs SuperMimic and mjlab, unmodified, at the commits pinned in
`pyproject.toml`:

```bash
git clone https://github.com/HybridRobotics/supersafe.git && cd supersafe
uv sync --extra onnx
```

Download the 40 LAFAN1 clips retargeted to the G1 and convert them to `data/lafan40`:

```bash
uv run python scripts/data/prepare_lafan.py --out-dir data/lafan40
```

LAFAN1 is Ubisoft's dataset under CC BY-NC-ND 4.0, and that license applies to the clips.

## Usage

Scenarios: `bodyball` (a ball thrown at the whole body) and `ground_stick` (a stick sweeping
through the feet). The defaults are the paper's settings. Runs are saved to
`logs/SuperMimic-MaxCoord-G1/<run name>/<date>/` and logged to Weights & Biases
(set `WANDB_MODE=offline` to log locally).

Train a policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> scripts/train.sh <bodyball|ground_stick>
```

Distill the safety budget into a student network that runs on the robot:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> scripts/distill.sh <RUN_DIR>
```

Evaluate on the 40 clips (collision rate, tracking error, falls):

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> scripts/eval.sh <RUN_DIR> <OUT_DIR>
```

## Sim-to-real

The hardware policy tracks in place, observes its start point and stays within 1 m of it. Train it
on 16 dance, fight and jump clips, distill the student, and export ONNX:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> scripts/train_sim2real.sh <bodyball|ground_stick>
CUDA_VISIBLE_DEVICES=<GPU_ID> scripts/distill.sh <RUN_DIR> configs/lafan_inplace16.txt
CUDA_VISIBLE_DEVICES=<GPU_ID> scripts/export_onnx.sh <RUN_DIR> <OUT_DIR>
```

See [docs/deploy.md](docs/deploy.md) for the ONNX inputs and outputs.

## Code structure

- `src/supersafe/epigraph/`: the epigraph form. Returns of the inner problem, and root finding for
  the safety budget `z*` (the outer problem).
- `src/supersafe/inner/`: the inner solver, which trains the budget-conditioned policy and critics
  through SuperMimic's differentiable world model.
- `src/supersafe/solver.py`: the interface between the two. Register another inner solver here to
  compare it with ours (`--inner-solver`).
- `src/supersafe/obstacles/`: the ball and ground stick scenarios.
- `src/supersafe/deploy/`: ONNX export.

## Citation

```bibtex
@misc{teng2026supersafe,
  title         = {SuperSafe: Safe Humanoid Whole-Body Control via Constrained Reinforcement Learning},
  author        = {Teng, Sangli and Cheng, Huixuan and Liu, Andy Yat Ho and Liao, Qiayuan and Sreenath, Koushil},
  year          = {2026},
  eprint        = {2612.22962},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.22962}
}
```

## License

Copyright 2026 The SuperSafe Authors.

Released under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE).
