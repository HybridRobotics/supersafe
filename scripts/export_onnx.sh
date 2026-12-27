#!/usr/bin/env bash
# Export a run to ONNX for deployment (docs/deploy.md): one file per clip and budget variant
# (z0: tracking only; level0: the distilled student at level 0), checked against PyTorch on 64 envs.
#   scripts/export_onnx.sh <run dir> <out dir> [clip list, default configs/lafan_inplace16.txt]
source "$(dirname "$0")/common.sh"
RUN=${1:?run dir}; OUT=${2:?out dir}; CLIPS=${3:-$CLIPS_INPLACE}
$PY src/supersafe/scripts/export_onnx.py --ef-dir "$RUN" --student "$RUN/student_tau09/zstudent.pt" \
  --registry-file "$CLIPS" --motion-dir "$MOTION_DIR" --variants z0,level0 --out-dir "$OUT" --check 64
