"""Independently recompute AP and threshold-based counts (closed-loop check, not relying on ultralytics' val / ap_per_class).

Pipeline:
    1) infer with conf=0.001, NMS IoU=0.7, imgsz=640;
    2) per image and per class, greedy matching in descending confidence order (IoU>=thr);
    3) COCO 101-point interpolated AP (same formula as ultralytics, for exact alignment);
    4) on the same predictions, filter at conf=0.25 / 0.5 and recompute the TP/FP/FN decomposition,
       used to cross-check the results of tools/error_analysis.py.

Usage (remote):
    python tools/verify_ap.py --model baseline=runs/detect/baseline_yolo11n/weights/best.pt \
        --model ema=runs/detect/baseline_yolo11n_ema/weights/best.pt --device 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import src.register  # noqa: F401
from ultralytics import YOLO

from error_analysis import CLASS_NAMES, box_iou, load_gt  # noqa: E402

IOU_THRS = np.round(np.arange(0.5, 1.0, 0.05), 2)
TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz  # numpy>=2 removed trapz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independent AP recomputation")
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--out", default="results/analysis/recheck")
    parser.add_argument("--half", action="store_true", help="FP16 inference, matching the model.val pipeline")
    return parser.parse_args()


def predict_all(model: YOLO, args: argparse.Namespace) -> list[dict]:
    img_dir = Path(args.data_root) / "images/val"
    label_dir = Path(args.data_root) / "labels/val"
    results = model.predict(source=str(img_dir), conf=0.001, iou=args.nms_iou, imgsz=args.imgsz,
                            device=args.device, stream=True, verbose=False, save=False,
                            max_det=300, half=args.half)
    frames = []
    for result in results:
        stem = Path(result.path).stem
        height, width = result.orig_shape
        gt, gcls = load_gt(label_dir / f"{stem}.txt", height, width)
        boxes = result.boxes
        if boxes is not None and len(boxes):
            conf = boxes.conf.cpu().numpy().astype(np.float64)
            order = np.argsort(-conf)
            frames.append({
                "stem": stem,
                "box": boxes.xyxy.cpu().numpy().astype(np.float64)[order],
                "conf": conf[order],
                "cls": boxes.cls.cpu().numpy().astype(int)[order],
                "gt": gt,
                "gt_cls": gcls,
            })
        else:
            frames.append({"stem": stem, "box": np.zeros((0, 4)), "conf": np.zeros(0),
                           "cls": np.zeros(0, dtype=int), "gt": gt, "gt_cls": gcls})
    return frames


def match_frame(frame: dict, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (tp_mask, iou_to_matched_gt) — greedy matching in descending confidence order."""
    n = len(frame["conf"])
    tp = np.zeros(n, dtype=bool)
    matched = np.zeros(len(frame["gt"]), dtype=bool)
    for i in range(n):
        ious = box_iou(frame["box"][i], frame["gt"])
        same = np.where(frame["gt_cls"] == frame["cls"][i])[0]
        candidates = [j for j in same if ious[j] >= thr and not matched[j]]
        if candidates:
            best = max(candidates, key=lambda j: ious[j])
            matched[best] = True
            tp[i] = True
    return tp, matched


def average_precision(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    if n_gt == 0 or len(conf) == 0 or tp.sum() == 0:
        return 0.0
    order = np.argsort(-conf)
    tp = tp[order]
    fp = ~tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    mrec = np.concatenate(([0.0], recall, [recall[-1] + 1e-9]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(TRAPEZOID(np.interp(x, mrec, mpre), x))


def compute_ap(frames: list[dict]) -> tuple[dict, float, float]:
    per_class = {}
    for class_id, name in enumerate(CLASS_NAMES):
        n_gt = sum(int((f["gt_cls"] == class_id).sum()) for f in frames)
        aps = []
        for thr in IOU_THRS:
            tp_all, conf_all = [], []
            for frame in frames:
                idx = np.where(frame["cls"] == class_id)[0]
                if len(idx) == 0:
                    continue
                sub = {"box": frame["box"][idx], "conf": frame["conf"][idx],
                       "cls": frame["cls"][idx], "gt": frame["gt"], "gt_cls": frame["gt_cls"]}
                tp, _ = match_frame(sub, float(thr))
                tp_all.append(tp)
                conf_all.append(sub["conf"])
            tp = np.concatenate(tp_all) if tp_all else np.zeros(0, dtype=bool)
            conf = np.concatenate(conf_all) if conf_all else np.zeros(0)
            aps.append(average_precision(tp, conf, n_gt))
        aps = np.array(aps)
        per_class[name] = {"ap50": float(aps[0]), "ap50_95": float(aps.mean()),
                           "gt": n_gt}
    ap50 = float(np.mean([v["ap50"] for v in per_class.values()]))
    ap50_95 = float(np.mean([v["ap50_95"] for v in per_class.values()]))
    return per_class, ap50, ap50_95


def decompose(frames: list[dict], conf_thr: float, match_iou: float) -> dict:
    stats = {name: {"tp": 0, "fn": 0, "fp_bg": 0, "fp_loc": 0, "fp_cls": 0, "fp_dup": 0}
             for name in CLASS_NAMES}
    for frame in frames:
        keep = np.where(frame["conf"] >= conf_thr)[0]
        matched = np.zeros(len(frame["gt"]), dtype=bool)
        for i in keep:
            name = CLASS_NAMES[frame["cls"][i]]
            ious = box_iou(frame["box"][i], frame["gt"])
            same = np.where(frame["gt_cls"] == frame["cls"][i])[0]
            same_ious = ious[same] if len(same) else np.zeros(0)
            same_ge = [j for j in same if ious[j] >= match_iou]
            free = [j for j in same_ge if not matched[j]]
            if free:
                best = max(free, key=lambda j: ious[j])
                matched[best] = True
                stats[name]["tp"] += 1
            elif same_ge:
                stats[name]["fp_dup"] += 1
            elif len(ious) and ious.max() >= match_iou:
                stats[name]["fp_cls"] += 1
            elif len(same_ious) and same_ious.max() >= 0.1:
                stats[name]["fp_loc"] += 1
            else:
                stats[name]["fp_bg"] += 1
        for j, gcls in enumerate(frame["gt_cls"]):
            if not matched[j]:
                stats[CLASS_NAMES[gcls]]["fn"] += 1
    overall = {"gt": int(sum(v["tp"] + v["fn"] for v in stats.values()))}
    for key in ["tp", "fn", "fp_bg", "fp_loc", "fp_cls", "fp_dup"]:
        overall[key] = int(sum(v[key] for v in stats.values()))
    overall["fp_total"] = overall["fp_bg"] + overall["fp_loc"] + overall["fp_cls"] + overall["fp_dup"]
    return {"per_class": stats, "overall": overall}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for spec in args.model:
        tag, weights = spec.split("=", 1)
        print(f"[verify] {tag}: {weights}", flush=True)
        model = YOLO(weights)
        frames = predict_all(model, args)
        per_class, ap50, ap50_95 = compute_ap(frames)
        report[tag] = {
            "weights": weights,
            "ap50": ap50,
            "ap50_95": ap50_95,
            "per_class": per_class,
            "conf025": decompose(frames, 0.25, args.match_iou)["overall"],
            "conf050": decompose(frames, 0.5, args.match_iou)["overall"],
        }
        print(f"  independent AP50={ap50:.4f} AP50-95={ap50_95:.4f}", flush=True)
        print(f"  conf0.25: {report[tag]['conf025']}", flush=True)
        print(f"  conf0.50: {report[tag]['conf050']}", flush=True)
    (out_dir / "verify_ap.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(f"[saved] {out_dir / 'verify_ap.json'}", flush=True)


if __name__ == "__main__":
    main()
