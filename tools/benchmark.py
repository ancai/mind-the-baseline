"""Unified latency benchmark: batch=1 forward only, warmed up then repeated to take the median.

Unlike the inline benchmark in evaluate.py, this can re-test any weights independently and writes reproducible JSON.
"""

from __future__ import annotations

import argparse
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


def rel_to_root(path: str | Path) -> str:
    """Write the path relative to the project root; fall back to an absolute path outside it, easing cross-machine reproduction."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="batch=1 latency benchmark")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default="results/tables")
    return parser.parse_args()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    args = parse_args()
    device = torch.device(f"cuda:{args.device}" if args.device.isdigit() else args.device)

    model = YOLO(args.weights)
    net = model.model.to(device).eval()
    if hasattr(net, "fuse"):
        net.fuse()

    dummy = torch.randn(1, 3, args.imgsz, args.imgsz, device=device)
    samples = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            net(dummy)
        sync(device)
        for _ in range(args.repeat):
            start = time.perf_counter()
            for _ in range(args.runs):
                net(dummy)
            sync(device)
            samples.append((time.perf_counter() - start) / args.runs * 1000)

    latency = statistics.median(samples)
    summary = {
        "name": args.name,
        "weights": rel_to_root(args.weights),
        "imgsz": args.imgsz,
        "protocol": f"batch=1 forward only, warmup={args.warmup}, {args.runs} runs x{args.repeat} median",
        "latency_ms": round(latency, 3),
        "fps": round(1000 / latency, 1),
        "samples_ms": [round(v, 3) for v in samples],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"bench_{args.name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{args.name}: {summary['latency_ms']} ms | {summary['fps']} FPS | samples={summary['samples_ms']}")


if __name__ == "__main__":
    main()
