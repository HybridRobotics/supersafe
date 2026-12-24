# Shared settings of the reproduction scripts (sourced, not run).
# Paths: MOTION_DIR (converted clips, scripts/data/prepare_lafan.py); the clip lists are in configs/.
# Every training default is the paper's setting (see train.py --help).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
MOTION_DIR=${MOTION_DIR:-$REPO/data/lafan40}
CLIPS_ALL=$REPO/configs/lafan40.txt          # 40 LAFAN1 clips (training and evaluation)
CLIPS_INPLACE=$REPO/configs/lafan_inplace16.txt  # 16 dance / fight / jump clips (sim-to-real)
PY=${PY:-uv run python}

scenario() {  # scenario <bodyball|ground_stick>: the training script's --scenario
  case "$1" in
    bodyball) echo ball ;;
    ground_stick) echo ground_stick ;;
    *) echo "task must be bodyball or ground_stick, got '$1'" >&2; exit 1 ;;
  esac
}

# Evaluation protocol: 2048 envs x 1500 steps (30 s), seed 7. usage: eval_one <run> <clips> <out> <label> [args]
eval_one() {
  local run=$1 clips=$2 out=$3 label=$4; shift 4
  mkdir -p "$out"
  $PY src/supersafe/scripts/eval.py --ef-dir "$run" \
    --mode stats --num-envs 2048 --steps 1500 --seed 7 \
    --registry-file "$clips" --motion-dir "$MOTION_DIR" --out-dir "$out" --label "$label" "$@"
}
