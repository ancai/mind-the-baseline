"""Unified interleaved latency benchmark: loads all weights once and times rounds interleaved to remove GPU state drift.

Outputs results/tables/bench_<tag>.json in the same format as tools/benchmark.py, for paper_figures.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.register  # noqa: E402,F401


def rel_to_root(path: Path) -> str:
    """Write the path relative to the project root; fall back to an absolute path outside it, easing cross-machine reproduction."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


TAGS = [
    "baseline_yolo11n_unified", "baseline_yolo11n_seed0", "baseline_yolo11n_seed1",
    "baseline_yolo11n_seed2", "baseline_yolo11n_seed3",
    "baseline_yolo11n_ema", "baseline_yolo11n_ema_seed0", "baseline_yolo11n_ema_seed1",
    "baseline_yolo11n_ema_seed2", "baseline_yolo11n_ema_seed3",
    "baseline_yolo11n_cbam_seed42", "baseline_yolo11n_cbam_seed0", "baseline_yolo11n_cbam_seed1",
    "baseline_yolo11n_cbam_seed2", "baseline_yolo11n_cbam_seed3",
    "baseline_yolo11n_caa_seed42", "baseline_yolo11n_caa_seed0", "baseline_yolo11n_caa_seed1",
    "baseline_yolo11n_ema_p34_seed42", "baseline_yolo11n_ema_p34_seed0", "baseline_yolo11n_ema_p34_seed1",
    "baseline_yolo11n_wiou_seed42", "baseline_yolo11n_wiou_seed0", "baseline_yolo11n_wiou_seed1",
    # Scratch-trained baseline (same initialization protocol as the attention variants); skipped automatically if not trained
    "baseline_scratch_seed42", "baseline_scratch_seed0", "baseline_scratch_seed1",
    "baseline_scratch_seed2", "baseline_scratch_seed3",
    "baseline_scratch_wiou_seed42", "baseline_scratch_wiou_seed0", "baseline_scratch_wiou_seed1",
    # Matched-width pretrained control (isomorphic to the scratch baseline; only backbone/neck initialization differs)
    "baseline_pretmatched_seed42", "baseline_pretmatched_seed0", "baseline_pretmatched_seed1",
    "baseline_pretmatched_seed2", "baseline_pretmatched_seed3",
]
RUN_DIR = {"baseline_yolo11n_unified": "baseline_yolo11n"}
RUNS = ROOT / "runs" / "detect"
OUT = ROOT / "results" / "tables"
RUNS_PER_ROUND = 200
ROUNDS = 3
WARMUP = 30
IMGSZ = 640


def main() -> None:
    device = torch.device("cuda:0")
    nets, weights = {}, {}
    for tag in TAGS:
        path = RUNS / RUN_DIR.get(tag, tag) / "weights" / "best.pt"
        if not path.exists():
            print(f"[skip] missing {path}", flush=True)
            continue
        model = YOLO(str(path))
        net = model.model.to(device).eval()
        if hasattr(net, "fuse"):
            net.fuse()
        nets[tag] = net
        weights[tag] = rel_to_root(path)
        print(f"[load] {tag}", flush=True)

    dummy = torch.randn(1, 3, IMGSZ, IMGSZ, device=device)
    samples: dict[str, list[float]] = {tag: [] for tag in nets}
    with torch.inference_mode():
        for tag, net in nets.items():
            for _ in range(WARMUP):
                net(dummy)
        torch.cuda.synchronize(device)
        for r in range(ROUNDS):
            for tag, net in nets.items():
                start = time.perf_counter()
                for _ in range(RUNS_PER_ROUND):
                    net(dummy)
                torch.cuda.synchronize(device)
                samples[tag].append((time.perf_counter() - start) / RUNS_PER_ROUND * 1000)
            print(f"[round {r + 1}/{ROUNDS}] done", flush=True)

    for tag, values in samples.items():
        latency = statistics.median(values)
        summary = {
            "name": tag,
            "weights": weights[tag],
            "imgsz": IMGSZ,
            "protocol": ("batch=1 forward only, interleaved across models, "
                         f"warmup={WARMUP}, {RUNS_PER_ROUND} runs x{ROUNDS} median"),
            "latency_ms": round(latency, 3),
            "fps": round(1000 / latency, 1),
            "samples_ms": [round(v, 3) for v in values],
        }
        (OUT / f"bench_{tag}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{tag}: {summary['latency_ms']} ms | {summary['fps']} FPS", flush=True)


if __name__ == "__main__":
    main()
