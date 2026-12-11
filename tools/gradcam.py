"""Grad-CAM comparison: class-response heatmaps of baseline vs EMA on the P3 detection branch.

Usage (remote; requires tools/error_analysis.py to have generated fp_<tag>.json first):
    python tools/gradcam.py \
        --model baseline=runs/detect/baseline_yolo11n/weights/best.pt \
        --model ema=runs/detect/baseline_yolo11n_ema/weights/best.pt

Sample selection: for each of crazing / pitted_surface / rolled-in_scale, pick
    2 improved samples (baseline has a background false positive, EMA removes it) +
    1 unresolved sample (both still have a background false positive).
Target layer: Detect.f[0] (P3 branch output; aligned automatically across models).
Class score: max confidence of the target class over all anchors in the decoded output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import src.register  # noqa: F401
from ultralytics import YOLO

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grad-CAM comparison")
    parser.add_argument("--model", action="append", required=True, help="tag=weights; the first is the reference model")
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--analysis-dir", default="results/analysis")
    parser.add_argument("--classes", default="crazing,pitted_surface,rolled-in_scale")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default="results/analysis/gradcam")
    return parser.parse_args()


def select_samples(analysis_dir: Path, tags: list[str], classes: list[str]) -> list[dict]:
    ref = json.loads((analysis_dir / f"fp_{tags[0]}.json").read_text())["per_image"]
    others = {t: json.loads((analysis_dir / f"fp_{t}.json").read_text())["per_image"] for t in tags[1:]}
    selected = []
    for cls in classes:
        improved, both_bad = [], []
        for stem, ref_stat in ref.items():
            ref_bg = ref_stat.get(cls, {}).get("fp_bg", 0)
            other_bg = sum(s.get(stem, {}).get(cls, {}).get("fp_bg", 0) for s in others.values())
            if ref_bg > 0 and other_bg == 0:
                improved.append(stem)
            elif ref_bg > 0 and other_bg > 0:
                both_bad.append(stem)
        for stem in sorted(improved)[:2]:
            selected.append({"stem": stem, "class": cls, "case": "improved"})
        for stem in sorted(both_bad)[:1]:
            selected.append({"stem": stem, "class": cls, "case": "unresolved"})
    return selected


def letterbox(img: np.ndarray, size: int):
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    meta = {"r": r, "nw": nw, "nh": nh, "top": top, "left": left, "h": h, "w": w}
    return canvas, meta


def gradcam(model: YOLO, canvas: np.ndarray, meta: dict, cls_id: int, device: str) -> np.ndarray:
    net = model.model.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(True)
    detect = net.model[-1]
    target = net.model[detect.f[0]]  # P3 branch output layer

    captured = {}

    def hook(_module, _inputs, output):
        captured["feat"] = output
        output.retain_grad()

    handle = target.register_forward_hook(hook)
    tensor = torch.from_numpy(canvas).permute(2, 0, 1).float().div_(255.0)[None].to(device)
    with torch.enable_grad():
        decoded = net(tensor)[0]
        score = decoded[0, 4 + cls_id, :].max()
        net.zero_grad(set_to_none=True)
        score.backward()
    handle.remove()

    feat, grad = captured["feat"], captured["feat"].grad
    alpha = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((alpha * feat).sum(dim=1))[0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    size = canvas.shape[0]
    cam = F.interpolate(cam[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    cam = cam[meta["top"]:meta["top"] + meta["nh"], meta["left"]:meta["left"] + meta["nw"]]
    cam = F.interpolate(cam[None, None], size=(meta["h"], meta["w"]), mode="bilinear",
                        align_corners=False)[0, 0]
    return cam.detach().cpu().numpy(), float(score.detach().cpu())


def overlay(img: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.55, heat, 0.45, 0)


def draw_gt(img: np.ndarray, label_path: Path, cls_id: int) -> np.ndarray:
    out = img.copy()
    h, w = img.shape[:2]
    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            c, cx, cy, bw, bh = map(float, line.split())
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            color = (0, 200, 0) if int(c) == cls_id else (160, 160, 160)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
    return out


def main() -> None:
    args = parse_args()
    if args.device.isdigit():
        args.device = f"cuda:{args.device}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tags, weights = zip(*[spec.split("=", 1) for spec in args.model])
    classes = args.classes.split(",")
    samples = select_samples(Path(args.analysis_dir), list(tags), classes)
    (out_dir / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2))
    print(f"[select] {len(samples)} samples: {[s['stem'] for s in samples]}", flush=True)

    models = {tag: YOLO(w) for tag, w in zip(tags, weights)}
    img_dir = Path(args.data_root) / "images/val"
    label_dir = Path(args.data_root) / "labels/val"

    for sample in samples:
        stem, cls, case = sample["stem"], sample["class"], sample["case"]
        cls_id = CLASS_NAMES.index(cls)
        candidates = list(img_dir.glob(f"{stem}.*"))
        if not candidates:
            continue
        img = cv2.imread(str(candidates[0]))
        canvas, meta = letterbox(img, args.imgsz)

        panels = [draw_gt(img, label_dir / f"{stem}.txt", cls_id)]
        titles = [f"GT ({cls})"]
        for tag in tags:
            cam, score = gradcam(models[tag], canvas, meta, cls_id, args.device)
            panels.append(overlay(img, cam))
            titles.append(f"{tag} score={score:.3f}")

        height = 320
        resized = [cv2.resize(p, (int(p.shape[1] * height / p.shape[0]), height)) for p in panels]
        gap = np.full((height, 6, 3), 255, dtype=np.uint8)
        row = []
        for panel, title in zip(resized, titles):
            cv2.putText(panel, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            row += [panel, gap]
        sheet = np.concatenate(row[:-1], axis=1)
        out_path = out_dir / f"{case}_{cls}_{stem}.png"
        cv2.imwrite(str(out_path), sheet)
        print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
