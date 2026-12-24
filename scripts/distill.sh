#!/usr/bin/env bash
# Distill the deployable budget z(o, level) from a run's critic (DAgger, 6000 steps x 2048 envs,
# levels 0 / -0.2 / -0.4, quantile tau 0.9, seed 3). Writes <run>/student_tau09/zstudent.pt.
#   scripts/distill.sh <run dir> [clip list, default configs/lafan40.txt; configs/lafan_inplace16.txt for sim-to-real runs]
source "$(dirname "$0")/common.sh"
RUN=${1:?run dir}
CLIPS=${2:-$CLIPS_ALL}
$PY src/supersafe/scripts/distill.py --ef-dir "$RUN" \
  --registry-file "$CLIPS" --motion-dir "$MOTION_DIR" --seed 3 \
  --levels=0,-0.2,-0.4 --tau 0.9 --out "$RUN/student_tau09/zstudent.pt"
