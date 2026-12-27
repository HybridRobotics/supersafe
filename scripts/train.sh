#!/usr/bin/env bash
# Train SuperSafe (the paper's runs): 40k iterations, 4096 envs, seed 42, 40 LAFAN1 clips.
#   scripts/train.sh <bodyball|ground_stick> [extra train.py flags]
# The run goes to logs/SuperMimic-MaxCoord-G1/ef_<task>/<date>/ (checkpoints every 1000 iterations).
source "$(dirname "$0")/common.sh"
TASK=${1:?task: bodyball | ground_stick}; shift
SCENARIO=$(scenario "$TASK")
$PY src/supersafe/scripts/train.py --scenario "$SCENARIO" \
  --registry-file "$CLIPS_ALL" --motion-dir "$MOTION_DIR" --run-name "ef_$TASK" "$@"
