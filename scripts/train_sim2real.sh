#!/usr/bin/env bash
# Train the hardware policy (--sim2real: in-place tracking, the start point as an input, a 1 m
# limit around it) on 16 dance / fight / jump clips; otherwise as scripts/train.sh. See docs/deploy.md.
#   scripts/train_sim2real.sh <bodyball|ground_stick> [extra train.py flags]
source "$(dirname "$0")/common.sh"
TASK=${1:?task: bodyball | ground_stick}; shift
SCENARIO=$(scenario "$TASK")
$PY src/supersafe/scripts/train.py --scenario "$SCENARIO" --sim2real \
  --registry-file "$CLIPS_INPLACE" --motion-dir "$MOTION_DIR" --run-name "ef_${TASK}_sim2real" "$@"
