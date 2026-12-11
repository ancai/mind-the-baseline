"""Unified evaluation script: overall/per-class metrics + params/GFLOPs/per-image latency.

Example usage:
    python tools/evaluate.py --weights runs/detect/train-4/weights/best.pt
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.register  # noqa: E402,F401 inject custom modules (EMA); required to load EMA weights


def rel_to_root(path: str | Path) -> str:
    """Write the path relative to the project root; fall back to an absolute path outside it, easing cross-machine reproduction."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO unified evaluation")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="neu-det.yml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--split", default="val")
    parser.add_argument("--name", help="Result filename prefix; defaults to run directory name and weights stem")
    parser.add_argument("--out", default="results/tables")
    parser.add_argument("--benchmark-warmup", type=int, default=20)
    parser.add_argument("--benchmark-runs", type=int, default=100)
    return parser.parse_args()


def resolve_device(value: str) -> torch.device:
    if value.isdigit():
        return torch.device(f"cuda:{value}")
    return torch.device(value)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark(
    model: YOLO, imgsz: int, device: torch.device, warmup: int, runs: int
) -> tuple[float, float]:
    """batch=1 forward-only latency (excluding preprocessing and NMS)."""
    net = model.model.eval()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    dummy = torch.randn(1, 3, imgsz, imgsz, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            net(dummy)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(runs):
            net(dummy)
        synchronize(device)
    latency_ms = (time.perf_counter() - start) / runs * 1000
    return latency_ms, 1000 / latency_ms


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.name or f"{Path(args.weights).parent.parent.name}_{Path(args.weights).stem}"

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        plots=False,
        verbose=False,
        project=str((out_dir / "val_runs").resolve()),
        name=tag,
        exist_ok=True,
    )

    box = metrics.box
    names = metrics.names
    class_ids = [int(i) for i in box.ap_class_index]
    nt_per_class = getattr(metrics, "nt_per_class", None)

    rows = []
    for index, class_id in enumerate(class_ids):
        rows.append(
            {
                "class_id": class_id,
                "class": names[class_id],
                "instances": int(nt_per_class[class_id]) if nt_per_class is not None else "",
                "precision": float(box.p[index]),
                "recall": float(box.r[index]),
                "mAP50": float(box.all_ap[index, 0]),
                "mAP50-95": float(box.all_ap[index].mean()),
            }
        )

    device = resolve_device(args.device)
    model.model.to(device).eval()
    if hasattr(model.model, "fuse"):
        model.model.fuse()

    with contextlib.redirect_stdout(io.StringIO()):
        layers, params, _grads, flops = model.model.info(verbose=True, imgsz=args.imgsz)
    latency_ms, fps = benchmark(
        model,
        args.imgsz,
        device,
        args.benchmark_warmup,
        args.benchmark_runs,
    )

    summary = {
        "tag": tag,
        "weights": rel_to_root(args.weights),
        "data": rel_to_root(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "classes": len(names),
        "instances": int(sum(nt_per_class)) if nt_per_class is not None else "",
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "params_m": round(params / 1e6, 3),
        "gflops": round(flops, 3),
        "layers": layers,
        "latency_ms": round(latency_ms, 3),
        "fps": round(fps, 1),
        "benchmark": "batch=1 forward only, no NMS",
        "per_class": rows,
    }

    (out_dir / f"{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (out_dir / f"{tag}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["class_id", "class", "instances", "precision", "recall", "mAP50", "mAP50-95"],
        )
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(
            {
                "class_id": "all",
                "class": "all",
                "instances": summary["instances"],
                "precision": round(summary["precision"], 4),
                "recall": round(summary["recall"], 4),
                "mAP50": round(summary["mAP50"], 4),
                "mAP50-95": round(summary["mAP50-95"], 4),
            }
        )

    lines = [
        f"### {tag}",
        "",
        f"weights: `{summary['weights']}`",
        "",
        f"params: {summary['params_m']} M | GFLOPs: {summary['gflops']} | "
        f"latency: {summary['latency_ms']} ms | FPS: {summary['fps']}",
        "",
        "| Class | Instances | P | R | mAP50 | mAP50-95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['class']} | {row['instances']} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['mAP50']:.3f} | {row['mAP50-95']:.3f} |"
        )
    lines.append(
        f"| **all** | {summary['instances']} | {summary['precision']:.3f} | "
        f"{summary['recall']:.3f} | {summary['mAP50']:.3f} | {summary['mAP50-95']:.3f} |"
    )
    (out_dir / f"{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\n[saved] {out_dir / tag}.json | .csv | .md")


if __name__ == "__main__":
    main()
