#!/usr/bin/env bash
# 从零重训基线（nc=6，无注意力），使其与 EMA/CBAM/CAA 变体口径一致。
#
# 背景：仓中基线此前用 models/yolo11n.pt（COCO 预训练初始化），
#       而注意力变体用 configs/models/*.yaml（随机初始化），二者初始化口径不同。
#       本脚本改用 configs/models/yolo11n.yaml 从零训练基线，消除该混淆。
#       同时用同一从零基线重跑 WIoU 消融（原 WIoU 也是预训练初始化）。
#
# 用法（在带 CUDA 的 GPU 机器上、仓库根目录执行）：
#   bash tools/retrain_scratch.sh            # 基线 5 seeds + WIoU 3 seeds
#   bash tools/retrain_scratch.sh baseline   # 仅基线 5 seeds
#   bash tools/retrain_scratch.sh wiou       # 仅 WIoU 3 seeds
#   SKIP_WIOU=1 bash tools/retrain_scratch.sh   # 仅基线
#
# 可用环境变量覆盖：PY / DATA / DEVICE / SEEDS_BASE / SEEDS_WIOU
#   PROJECT 默认留空 => 输出到 ultralytics 默认的 runs/detect/<name>；
#   不要设成 runs/detect，否则会被 ultralytics 再拼一层变成 runs/detect/runs/detect。
#
# 产物（默认路径）：
#   runs/detect/baseline_scratch_seed{42,0,1,2,3}/weights/best.pt
#   runs/detect/baseline_scratch_wiou_seed{42,0,1}/weights/best.pt
#
# 注意：configs/train_baseline.yaml 中 exist_ok=false，重复同名实验会报错；
#       如需重跑，请先删除对应 runs/detect/<name> 或改 --name。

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

# 公共参数（不含 seed / name / iou-loss）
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
  *) echo "未知模式: $MODE (可选: baseline | wiou | all)"; exit 1 ;;
esac

echo "[done] 训练完成。下一步评估并聚合，见命令清单。"
