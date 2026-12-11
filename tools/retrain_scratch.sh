#!/usr/bin/env bash
# Retrain the scratch baseline (nc=6, no attention) and the WIoU ablation from scratch so they share the same initialization protocol as the EMA/CBAM/CAA variants.
#
# Usage (run from the repository root on a CUDA GPU machine):
#   bash tools/retrain_scratch.sh            # baseline 5 seeds + WIoU 3 seeds
#   bash tools/retrain_scratch.sh baseline   # baseline 5 seeds only
#   bash tools/retrain_scratch.sh wiou       # WIoU 3 seeds only
#   SKIP_WIOU=1 bash tools/retrain_scratch.sh   # baseline only
#
# Overridable environment variables: PY / DATA / DEVICE / SEEDS_BASE / SEEDS_WIOU
#   PROJECT defaults to empty => output goes to ultralytics' default runs/detect/<name>;
#   do not set it to runs/detect, or ultralytics appends another layer and yields runs/detect/runs/detect.
#
# Outputs (default paths):
#   runs/detect/baseline_scratch_seed{42,0,1,2,3}/weights/best.pt
#   runs/detect/baseline_scratch_wiou_seed{42,0,1}/weights/best.pt
#
# Note: configs/train_baseline.yaml sets exist_ok=false, so re-running an experiment with the same name errors out;
#       to rerun, delete the corresponding runs/detect/<name> or change --name.

set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python}"
DATA="${DATA:-neu-det.yml}"
DEVICE="${DEVICE:-0}"
PROJECT="${PROJECT:-}"
MODE="${1:-all}"

SEEDS_BASE="${SEEDS_BASE:-42 0 1 2 3}"
SEEDS_WIOU="${SEEDS_WIOU:-42 0 1}"
[ "${SKIP_WIOU:-0}" = "1" ] && MODE="baseline"

BASE_MODEL="configs/models/yolo11n.yaml"

# Common arguments (without seed / name / iou-loss)
COMMON=(--config configs/train_baseline.yaml --model "$BASE_MODEL" --data "$DATA" --device "$DEVICE")
if [ -n "$PROJECT" ]; then COMMON+=(--project "$PROJECT"); fi

train_baseline() {
  for s in $SEEDS_BASE; do
    local name="baseline_scratch_seed${s}"
    echo "===== [scratch baseline] seed=${s} -> ${name} ====="
    "$PY" train.py "${COMMON[@]}" --seed "$s" --name "$name"
  done
}

train_wiou() {
  for s in $SEEDS_WIOU; do
    local name="baseline_scratch_wiou_seed${s}"
    echo "===== [scratch baseline + WIoU] seed=${s} -> ${name} ====="
    "$PY" train.py "${COMMON[@]}" --seed "$s" --name "$name" --iou-loss WIoU
  done
}

case "$MODE" in
  baseline) train_baseline ;;
  wiou)     train_wiou ;;
  all)      train_baseline; train_wiou ;;
  *) echo "Unknown mode: $MODE (choices: baseline | wiou | all)"; exit 1 ;;
esac

echo "[done] Training complete. See the command list for the next evaluation and aggregation steps."
