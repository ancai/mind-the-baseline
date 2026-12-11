"""统一交错延迟基准：一次加载全部权重，按轮次交错计时，消除 GPU 状态漂移。

输出与 tools/benchmark.py 一致的 results/tables/bench_<tag>.json，供 paper_figures 使用。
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
    """把路径写成项目根相对路径；不在项目内时回退为绝对路径，便于跨机器复现。"""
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
    # 从零重训基线（与注意力变体初始化口径一致）；未训练时脚本自动跳过
    "baseline_scratch_seed42", "baseline_scratch_seed0", "baseline_scratch_seed1",
    "baseline_scratch_seed2", "baseline_scratch_seed3",
    "baseline_scratch_wiou_seed42", "baseline_scratch_wiou_seed0", "baseline_scratch_wiou_seed1",
    # 等宽预训练对照（与从零基线同构，仅 backbone/neck 初始化不同）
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
