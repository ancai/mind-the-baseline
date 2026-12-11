"""诊断：用 ultralytics 官方 ap_per_class 在自采预测上复算，定位 AP 差异来源。

步骤：
    1) 用与 verify_ap 相同的方式采集预测与匹配结果；
    2) 调用 ultralytics.utils.metrics.ap_per_class（与 val 内部完全同一函数）；
    3) 对比 verify_ap 的自实现 AP 与 model.val() 报告值。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import src.register  # noqa: F401
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from verify_ap import IOU_THRS, parse_args, predict_all


def main() -> None:
    sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:]]
    args = parse_args()
    for spec in args.model:
        tag, weights = spec.split("=", 1)
        print(f"\n===== {tag}: {weights}", flush=True)
        model = YOLO(weights)
        frames = predict_all(model, args)

        tps, confs, pcls = [], [], []
        for frame in frames:
            if len(frame["conf"]) == 0:
                continue
            row = np.zeros((len(frame["conf"]), len(IOU_THRS)), dtype=bool)
            for t, thr in enumerate(IOU_THRS):
                from verify_ap import match_frame
                sub = {"box": frame["box"], "conf": frame["conf"], "cls": frame["cls"],
                       "gt": frame["gt"], "gt_cls": frame["gt_cls"]}
                tp, _ = match_frame(sub, float(thr))
                row[:, t] = tp
            tps.append(row)
            confs.append(frame["conf"])
            pcls.append(frame["cls"])

        tp = np.concatenate(tps)
        conf = np.concatenate(confs)
        pred_cls = np.concatenate(pcls)
        target_cls = np.concatenate([f["gt_cls"] for f in frames])
        n_pred = len(conf)
        out = ap_per_class(tp, conf, pred_cls, target_cls)
        ap = next(np.asarray(o) for o in out if np.asarray(o).ndim == 2 and np.asarray(o).shape[1] == 10)
        ap_class = np.arange(len(ap))
        print(f"preds@0.001={n_pred}  gt={len(target_cls)}")
        print(f"official ap_per_class: AP50={ap[:, 0].mean():.4f}  AP50-95={ap.mean():.4f}")
        for i, c in enumerate(ap_class):
            print(f"   {CLASS_NAMES[int(c)]:16s} AP50={ap[i, 0]:.4f} AP={ap[i].mean():.4f}")

        metrics = model.val(data="neu-det.yml", imgsz=640, batch=32, device=args.device,
                            plots=False, verbose=False, split="val")
        print(f"model.val():           AP50={metrics.box.map50:.4f}  AP50-95={metrics.box.map:.4f}")
        per = {metrics.names[int(i)]: (float(metrics.box.all_ap[j, 0]),
                                       float(metrics.box.all_ap[j].mean()))
               for j, i in enumerate(metrics.box.ap_class_index)}
        for name, (a50, a) in per.items():
            print(f"   {name:16s} AP50={a50:.4f} AP={a:.4f}")


if __name__ == "__main__":
    from verify_ap import CLASS_NAMES  # noqa: E402
    main()
