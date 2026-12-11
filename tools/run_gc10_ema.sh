#!/usr/bin/env bash
# GC10-DET: EMA (P3-P5) with scratch initialization from YAML across 3 seeds, protocol identical to tools/run_gc10.sh.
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

run gc10_ema_seed42 --model configs/models/yolo11n-ema.yaml --seed 42 &
run gc10_ema_seed0 --model configs/models/yolo11n-ema.yaml --seed 0 &
wait

run gc10_ema_seed1 --model configs/models/yolo11n-ema.yaml --seed 1
echo "[all done] $(date '+%m-%d %H:%M:%S')"
