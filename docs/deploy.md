# Deploying a SuperSafe policy

This repository trains a policy and exports it to ONNX. The program that runs the ONNX on the
robot (state estimation, motion capture, the joint PD loop) is not part of this repository.
This page describes the contract between the two: what goes into the graph and what comes out.

The format extends mjlab's motion-tracking ONNX (one file per clip, the reference motion baked
in, batch 1). The changes are: the obstacle as an extra input; the safety budget `z`, computed
inside the graph; and, for sim-to-real runs, the episode's start point. A controller that already
runs mjlab tracking ONNX files only has to feed these extra inputs.

## Exporting

```bash
uv sync --extra onnx   # onnxruntime, for the parity check
scripts/export_onnx.sh <run dir> <out dir>              # z0 and level0, on the 16 sim-to-real clips
# or directly:
uv run python src/supersafe/scripts/export_onnx.py --ef-dir <run dir> \
  --student <run dir>/student_tau09/zstudent.pt --registry-file configs/lafan_inplace16.txt \
  --motion-dir data/lafan40 --variants z0,level0,level-0.2 --out-dir <out dir> --check 64
```

This writes one file per (variant, clip): `<out dir>/<name>-<variant>/<name>-<variant>-<clip>.onnx`.
`--check N` runs N simulated robots and compares the ONNX graph with the PyTorch policy at every
step. It covers normal operation, a lost obstacle and a lost robot, and writes the maximum errors
to `parity.json`; expect errors around 1e-5.

**Budget variants** (how cautious the policy is):

| variant | budget `z` | behaviour |
|---|---|---|
| `z0` | 0 | tracking only; the policy ignores the obstacle |
| `level0` | the distilled student `z(o, 0)` | dodges when the critic predicts a hit, tracks otherwise (the paper's setting) |
| `level-0.2`, `level-0.4` | `z(o, -0.2)`, `z(o, -0.4)` | more conservative: keeps a larger margin |
| `z<v>` | constant `v` in [0, 5] | for testing |

The student is a small MLP inside the graph, so each file is a complete controller.

## Inputs

All inputs are float32 with batch dimension 1. Each file's metadata (`onnx.load(f).metadata_props`)
repeats the layouts below in the keys `obs_layout`, `obstacle_layout`, `ball_valid`, `origin` and
`torso_valid`, together with the joint order, gains, `action_scale` and `default_joint_pos`.

| name | shape | content |
|---|---|---|
| `obs` | (1, 10·93 + 640) | proprioception and the motion command, laid out as in mjlab's tracking ONNX (below) |
| `time_step` | (1, 1) | frame index into the clip at 50 Hz: 0 at the start, +1 every control step |
| `obstacle` | (1, 30) ball / (1, 50) stick | the obstacle seen by motion capture over the last 10 control steps (below) |
| `ball_valid` | (1, 1) | 1 = `obstacle` holds live readings; 0 = the obstacle is lost |
| `origin` | (1, 2) | sim-to-real runs only: the start point in the pelvis frame (below) |
| `torso_valid` | (1, 1) | sim-to-real runs only: 1 = the pelvis pose from motion capture is live |

**`obs`.** The first part is a proprioception history of 10 frames, oldest first, stored term by term (all 10
frames of one term, then the next). The terms are `projected_gravity` (3), `base_ang_vel` (3),
`joint_pos` (29), `joint_vel` (29) and the last `actions` (29), with mjlab's tracking-task
scaling. The second part is the goal: `command` (10 future reference frames × 58) and
`motion_anchor_ori_b` (10 × 6), as in mjlab. See the metadata keys `observation_names` and
`observation_history_lengths`. The robot's global position is not an input.

**`obstacle`.** The obstacle is observed by motion capture. Keep the last 10 readings at the control rate
(newest first) and express all of them in the **current** pelvis frame: subtract the current
pelvis position and rotate by the inverse of the current pelvis orientation.

- Ball: 3 numbers per frame, the ball centre (x, y, z).
- Ground stick: 5 numbers per frame. The first 3 are the point of the stick's line closest to the
  pelvis. The last 2 are (cos 2a, sin 2a), where a is the line's yaw. Both are in the pelvis frame
  and come from the two tracked ends of the stick. The angle is doubled because a line has no head or tail.

Training added 3 mm of uniform noise and a 0–1 step (0–20 ms) latency to these readings.
Readings with more latency or noise are outside what the policy was trained on.

## Outputs

| name | shape | content |
|---|---|---|
| `actions` | (1, 29) | joint position targets: `default_joint_pos + action_scale * actions`, tracked by PD with `joint_stiffness` / `joint_damping` (metadata) |
| `z` | (1, 1) | the budget that was used (0 when the obstacle is lost); useful for logging |
| `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w` | | the reference motion at `time_step`, as in mjlab's tracking ONNX |

## When the motion capture loses something

The graph handles lost signals itself, so the controller only has to set the flags. A non-finite
value (NaN or inf) in `obstacle` or `origin` counts as lost too.

**Obstacle lost** (`ball_valid = 0`, or a non-finite `obstacle`):

- The budget is set to `z = 0`, so the policy only tracks.
- The actor sees a placeholder obstacle that never attacks: a ball orbiting the pelvis 1.45 m away, or a
  stick lying still 3 m in front of the robot.
- The policy keeps dancing.
- After a loss, set `ball_valid = 1` again only once the 10-frame history holds 10 real readings.
  Do not mix stale and fresh frames.

**Robot lost** (`torso_valid = 0`, or a non-finite `origin`; sim-to-real files only):

- Without the pelvis pose, neither the obstacle nor the start point can be expressed in the pelvis frame.
- The graph therefore treats the obstacle as lost too (z = 0, placeholder), whatever `ball_valid` says.
- It sets `origin = (0, 0)`, which means "at the start": no pull back.
- `origin` has no history, so set `torso_valid = 1` again as soon as the pose is back.

## The start point (sim-to-real runs)

The paper runs track each clip's global root trajectory. On hardware we instead want the robot to dance in
place and come back after a dodge pushes it away. `scripts/train_sim2real.sh` trains such a
policy: it passes `--sim2real`, which makes three changes (`SIM2REAL` in `supersafe/config.py`):

- **In-place tracking** (`global_pos_target=start`, reward width `global_pos_std=1.0`). The root-position reward pulls toward the episode's start
  point instead of the clip's own path.
- **Start-point input** (`origin_obs=1`). The actor sees where the start point is.
  - `origin` is the start point's position in the pelvis frame. Take the start point (x, y) at the pelvis height, subtract the current pelvis position, rotate into the pelvis frame and keep x, y.
  - The start point is the pelvis xy recorded by motion capture when the run starts.
  - In training it was perturbed by up to 0.5 m per episode, plus 1 cm of noise per step, so it does not need to be exact.
- **Distance limit** (`pos_limit=1.0`). Leaving a 1 m radius around the start point is a safety
  violation, handled by the same safe-set machinery as the obstacle. The policy trades dodging
  against staying near the start.

The policy recovers from displacements of up to about 1.5 m. When started more than about 3 m away, it lunges
toward the start and can fall. Start each run with the robot at its start point.

These runs train on 16 in-place clips (`configs/lafan_inplace16.txt`: dances, fights, jumps).
Distill and export them with that clip list.
