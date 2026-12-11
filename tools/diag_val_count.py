"""诊断 2：统计 val 内部每个 batch 的实际预测框数，与 predict 管线对比。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import src.register  # noqa: F401
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator


class CountingValidator(DetectionValidator):
    counts: list[int] = []
    confs: list[np.ndarray] = []

    def postprocess(self, preds):
        out = super().postprocess(preds)
        for o in out:
            self.counts.append(len(o))
            if len(o):
                if isinstance(o, dict):
                    self.confs.append(np.asarray(o["conf"].detach().cpu()).reshape(-1))
                else:
                    self.confs.append(o[:, 4].cpu().numpy())
        return out


def main() -> None:
    weights = sys.argv[1]
    model = YOLO(weights)
    CountingValidator.counts = []
    CountingValidator.confs = []
    metrics = model.val(data="neu-det.yml", imgsz=640, batch=32, device="0", plots=False,
                        verbose=False, split="val", validator=CountingValidator)
    total = sum(CountingValidator.counts)
    conf = np.concatenate(CountingValidator.confs) if CountingValidator.confs else np.zeros(0)
    print(f"[val] images={len(CountingValidator.counts)} preds@0.001={total}")
    for thr in (0.25, 0.5):
        print(f"[val] preds@{thr}={int((conf >= thr).sum())}")
    print(f"[val] mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
