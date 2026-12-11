#!/usr/bin/env bash
# GC10-DET 跨数据集验证：3 基线 × 3 seeds（42/0/1），其余协议与 NEU-DET 主实验完全一致
# （300 epochs、AdamW、imgsz 640、batch 64、同增强），只改 data/model/seed。
# 两两并行（4090 24GB 足够），每组跑完再启动下一组。
# 用法：bash tools/run_gc10.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
PY=${PY:-python3}
CFG=configs/train_baseline.yaml
DATA=gc10-det.yml

run() {
  local name=$1; shift
  echo "[start] $name $(date '+%m-%d %H:%M:%S')"
  "$PY" train.py --config "$CFG" --data "$DATA" --device 0 --name "$name" "$@" \
    > "runs_gc10_${name}.log" 2>&1
  echo "[done] $name $(date '+%m-%d %H:%M:%S') exit=$?"
}

echo "[queue] pairs, seed=42/0/1"

run gc10_scratch_seed42 --model configs/models/yolo11n.yaml --seed 42 &
run gc10_stock_seed42 --model models/yolo11n.pt --seed 42 &
wait

run gc10_pretmatched_seed42 --model configs/models/yolo11n.yaml --init-weights models/yolo11n.pt --seed 42 &
run gc10_scratch_seed0 --model configs/models/yolo11n.yaml --seed 0 &
wait

run gc10_stock_seed0 --model models/yolo11n.pt --seed 0 &
run gc10_pretmatched_seed0 --model configs/models/yolo11n.yaml --init-weights models/yolo11n.pt --seed 0 &
wait

run gc10_scratch_seed1 --model configs/models/yolo11n.yaml --seed 1 &
run gc10_stock_seed1 --model models/yolo11n.pt --seed 1 &
wait

run gc10_pretmatched_seed1 --model configs/models/yolo11n.yaml --init-weights models/yolo11n.pt --seed 1
echo "[all done] $(date '+%m-%d %H:%M:%S')"
