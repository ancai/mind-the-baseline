"""诊断 3：直接捕获 val 内部预测，用自实现 AP 复算，判定差异来源。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import src.register  # noqa: F401
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

from verify_ap import compute_ap


class CaptureValidator(DetectionValidator):
    frames: list[dict] = []

    def update_metrics(self, preds, batch):
        frames = []
        for i in range(len(preds)):
            p = preds[i]
            if isinstance(p, dict):
                def pick(*names):
                    for n in names:
                        if n in p:
                            return p[n].detach().cpu().numpy()
                    raise KeyError(f"{list(p)}")
                box = pick("bbox", "bboxes", "boxes", "xyxy")
                conf = pick("conf", "confidence", "scores").reshape(-1)
                cls = pick("cls", "classes").astype(int).reshape(-1)
            else:
                p = p.detach().cpu().numpy()
                box, conf, cls = p[:, :4], p[:, 4], p[:, 5].astype(int)
            order = np.argsort(-conf)
            h, w = batch["ori_shape"][i]
            mask = batch["batch_idx"] == i
            gt = batch["bboxes"][mask].detach().cpu().numpy().copy()
            gcls = batch["cls"][mask].detach().cpu().numpy().astype(int).reshape(-1)
            gt_xyxy = np.stack([
                (gt[:, 0] - gt[:, 2] / 2) * w, (gt[:, 1] - gt[:, 3] / 2) * h,
                (gt[:, 0] + gt[:, 2] / 2) * w, (gt[:, 1] + gt[:, 3] / 2) * h,
            ], axis=1) if len(gt) else np.zeros((0, 4))
            frames.append({"box": box[order], "conf": conf[order], "cls": cls[order],
                           "gt": gt_xyxy, "gt_cls": gcls})
        CaptureValidator.frames.extend(frames)
        return super().update_metrics(preds, batch)


def main() -> None:
    weights = sys.argv[1]
    model = YOLO(weights)
    CaptureValidator.frames = []
    metrics = model.val(data="neu-det.yml", imgsz=640, batch=32, device="0", plots=False,
                        verbose=False, split="val", validator=CaptureValidator)
    frames = CaptureValidator.frames
    all_conf = np.concatenate([f["conf"] for f in frames]) if frames else np.zeros(0)
    print(f"[capture] images={len(frames)} preds={len(all_conf)} "
          f"min_conf={all_conf.min():.5f} preds@0.25={int((all_conf >= 0.25).sum())} "
          f"preds@0.5={int((all_conf >= 0.5).sum())}")
    _, ap50, ap95 = compute_ap(frames)
    print(f"[capture] self AP50={ap50:.4f} AP50-95={ap95:.4f} | val AP50={metrics.box.map50:.4f} "
          f"AP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
