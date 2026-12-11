"""Error decomposition: split validation-set FPs into background, localization, classification, and duplicate errors, and count FNs.

Usage (remote):
    python tools/error_analysis.py \
        --model baseline=runs/detect/baseline_yolo11n/weights/best.pt \
        --model ema=runs/detect/baseline_yolo11n_ema/weights/best.pt \
        --model cbam=runs/detect/baseline_yolo11n_cbam_seed42/weights/best.pt

Protocol (identical for all models to ensure comparability):
    - conf=0.25, NMS IoU=0.7, imgsz=640;
    - predictions greedily matched to GT in descending conf order:
        TP      : IoU>=0.5 and same class (GT not already taken);
        FP_cls  : IoU>=0.5 but different class (the corresponding GT still counts as FN);
        FP_dup  : IoU>=0.5 and same class, but the GT is already taken by a higher-scoring prediction;
        FP_loc  : max IoU with a same-class GT in [0.1, 0.5);
        FP_bg   : IoU with every GT <0.1 (pure background false positive);
        FN      : GT not matched by any same-class TP.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import src.register  # noqa: F401  register custom modules so EMA/CBAM weights can be loaded
from ultralytics import YOLO

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
METRICS = ["tp", "fp_bg", "fp_loc", "fp_cls", "fp_dup", "fn"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NEU-DET validation-set error decomposition")
    parser.add_argument("--model", action="append", required=True, help="tag=weights path, may be passed multiple times")
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default="results/analysis")
    return parser.parse_args()


def box_iou(pred: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """IoU between pred [4] xyxy and gts [N,4] xyxy."""
    if len(gts) == 0:
        return np.zeros(0)
    x1 = np.maximum(pred[0], gts[:, 0])
    y1 = np.maximum(pred[1], gts[:, 1])
    x2 = np.minimum(pred[2], gts[:, 2])
    y2 = np.minimum(pred[3], gts[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_p = (pred[2] - pred[0]) * (pred[3] - pred[1])
    area_g = (gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1])
    return inter / (area_p + area_g - inter + 1e-9)


def load_gt(label_path: Path, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, classes = [], []
    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            c, cx, cy, w, h = map(float, line.split())
            boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                          (cx + w / 2) * width, (cy + h / 2) * height])
            classes.append(int(c))
    return np.array(boxes).reshape(-1, 4), np.array(classes, dtype=int)


def analyze(model: YOLO, args: argparse.Namespace):
    img_dir = Path(args.data_root) / "images/val"
    label_dir = Path(args.data_root) / "labels/val"
    totals = {name: defaultdict(int) for name in CLASS_NAMES}
    per_image = {}
    results = model.predict(source=str(img_dir), conf=args.conf, iou=args.nms_iou,
                            imgsz=args.imgsz, device=args.device, stream=True,
                            verbose=False, save=False)
    for result in results:
        stem = Path(result.path).stem
        height, width = result.orig_shape
        gt_boxes, gt_cls = load_gt(label_dir / f"{stem}.txt", height, width)
        matched = np.zeros(len(gt_boxes), dtype=bool)
        image_stat = {name: defaultdict(int) for name in CLASS_NAMES}

        preds = result.boxes
        if preds is not None and len(preds):
            order = np.argsort(-preds.conf.cpu().numpy())
            xyxy = preds.xyxy.cpu().numpy()[order]
            pcls = preds.cls.cpu().numpy().astype(int)[order]
        else:
            xyxy, pcls = np.zeros((0, 4)), np.zeros(0, dtype=int)

        for box, cls in zip(xyxy, pcls):
            name = CLASS_NAMES[cls]
            ious = box_iou(box, gt_boxes)
            same = np.where(gt_cls == cls)[0]
            same_ious = ious[same] if len(same) else np.zeros(0)

            same_ge = [i for i in same if ious[i] >= args.match_iou]
            free = [i for i in same_ge if not matched[i]]
            if free:
                chosen = max(free, key=lambda i: ious[i])
                matched[chosen] = True
                image_stat[name]["tp"] += 1
            elif same_ge:
                image_stat[name]["fp_dup"] += 1
            elif len(ious) and ious.max() >= args.match_iou:
                image_stat[name]["fp_cls"] += 1  # wrong class; the GT stays unmatched and counts as FN
            elif len(same_ious) and same_ious.max() >= 0.1:
                image_stat[name]["fp_loc"] += 1
            else:
                image_stat[name]["fp_bg"] += 1

        for i, gcls in enumerate(gt_cls):
            if not matched[i]:
                image_stat[CLASS_NAMES[gcls]]["fn"] += 1

        for name in CLASS_NAMES:
            for key, value in image_stat[name].items():
                totals[name][key] += value
        per_image[stem] = {name: dict(stats) for name, stats in image_stat.items()}

    rows = []
    for name in CLASS_NAMES:
        row = {"class": name, "gt": int((totals[name]["tp"] + totals[name]["fn"]))}
        for key in METRICS:
            row[key] = int(totals[name][key])
        row["fp_total"] = int(sum(totals[name][k] for k in ["fp_bg", "fp_loc", "fp_cls", "fp_dup"]))
        rows.append(row)
    overall = {"class": "all"}
    for key in ["gt", *METRICS, "fp_total"]:
        overall[key] = int(sum(row[key] for row in rows))
    return {"per_class": rows, "overall": overall, "per_image": per_image}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}

    for spec in args.model:
        tag, weights = spec.split("=", 1)
        print(f"[analyze] {tag}: {weights}", flush=True)
        model = YOLO(weights)
        result = analyze(model, args)
        summaries[tag] = {"per_class": result["per_class"], "overall": result["overall"]}
        (out_dir / f"fp_{tag}.json").write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8")
        print(f"  overall: {result['overall']}", flush=True)

    lines = ["### FP decomposition (conf=0.25, match IoU=0.5, 360 validation images)", ""]
    header = "| Class | Model | GT | TP | FN | FP_bg | FP_loc | FP_cls | FP_dup | FP_total |"
    lines += [header, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in CLASS_NAMES + ["all"]:
        for tag, summary in summaries.items():
            rows = summary["per_class"] if name != "all" else None
            row = next(r for r in rows if r["class"] == name) if rows else summary["overall"]
            lines.append(
                f"| {name} | {tag} | {row['gt']} | {row['tp']} | {row['fn']} | "
                f"{row['fp_bg']} | {row['fp_loc']} | {row['fp_cls']} | {row['fp_dup']} | {row['fp_total']} |")
    (out_dir / "fp_decomposition.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "fp_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"[saved] {out_dir}/fp_decomposition.md | fp_summary.json | fp_<tag>.json")


if __name__ == "__main__":
    main()
