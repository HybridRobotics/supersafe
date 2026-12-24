#!/usr/bin/env bash
# Evaluate one run on the 40 clips (2048 envs x 1500 steps, pushes on, seed 7): tracking only (z = 0),
# the exact budget z*(x) at levels 0 / -0.2 / -0.4, and the distilled student at the same levels.
# One <label>.json per setting in <out dir> (collision rate, tracking errors, falls, ...).
#   scripts/eval.sh <run dir> <out dir>
source "$(dirname "$0")/common.sh"
RUN=${1:?run dir}
OUT=${2:?out dir}
STUDENT=$RUN/student_tau09/zstudent.pt
eval_one "$RUN" "$CLIPS_ALL" "$OUT" z0 --keep-push --budget 0
for l in 0 -0.2 -0.4; do
  eval_one "$RUN" "$CLIPS_ALL" "$OUT" "zstar_l$l" --keep-push --budget zstar --level="$l"
  [[ -f "$STUDENT" ]] && eval_one "$RUN" "$CLIPS_ALL" "$OUT" "student_l$l" --keep-push --budget student --student "$STUDENT" --level="$l"
done
