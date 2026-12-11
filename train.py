"""Unified training entry point: reads a YAML config, with command-line arguments overriding it."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml
import torch
from ultralytics import YOLO

import src.register  # noqa: F401 inject custom modules (EMA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO training entry point")
    parser.add_argument("--config", default="configs/train_baseline.yaml")
    parser.add_argument("--model", help="Model path or model YAML")
    parser.add_argument("--data", help="Dataset config")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", help="0 / mps / cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--project", help="Output root directory")
    parser.add_argument("--name", help="Experiment name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--iou-loss", dest="iou_loss", help="Custom box regression loss such as WIoU; training only")
    parser.add_argument(
        "--init-weights",
        dest="init_weights",
        help="Transfer shape-matching pretrained layers from a .pt file; model architecture is still defined by the --model YAML",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    overrides = {
        key: value
        for key, value in vars(args).items()
        if key not in {"config", "resume"} and value is not None
    }
    config.update(overrides)
    config["resume"] = args.resume

    model_path = config.pop("model")
    iou_loss = config.pop("iou_loss", None)
    init_weights = config.pop("init_weights", None)
    print(f"[train] config={args.config}")
    print(f"[train] model={model_path}")
    print(f"[train] iou_loss={iou_loss}")
    print(f"[train] init_weights={init_weights}")
    print(f"[train] args={config}")

    model = YOLO(model_path)
    if init_weights:
        # Transfer only shape-matching tensors (backbone/neck + BN statistics); the Detect head keeps random init.
        # Do not use model.load() — it rebuilds the Detect head from the .pt (81-class width), breaking the matched-width protocol.
        # After transfer, save to a temporary .pt and reload as a checkpoint: otherwise ultralytics' trainer
        # rebuilds the model from args.model (yaml) when self.ckpt is empty, discarding the in-memory weights.
        ckpt = torch.load(init_weights, map_location="cpu", weights_only=False)
        src_model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        src = src_model.float().state_dict()
        dst = model.model.state_dict()
        head_prefix = f"model.{len(model.model.model) - 1}."  # Keep the entire Detect layer randomly initialized
        matched = {
            k: v
            for k, v in src.items()
            if k in dst and v.shape == dst[k].shape and not k.startswith(head_prefix)
        }
        dst.update(matched)
        model.model.load_state_dict(dst, strict=True)
        tmp_pt = Path(tempfile.gettempdir()) / f"init_{Path(model_path).stem}.pt"
        model.save(tmp_pt)
        model = YOLO(str(tmp_pt))
        print(f"[train] transferred {len(matched)}/{len(dst)} tensors (backbone/neck) from {init_weights}; checkpoint={tmp_pt}")
    if iou_loss == "WIoU":
        from src.modules.wiou import WIoUDetectionLoss

        def _swap_criterion(trainer) -> None:
            inner = getattr(trainer.model, "module", trainer.model)
            inner.criterion = WIoUDetectionLoss(inner)

        model.add_callback("on_train_start", _swap_criterion)
    model.train(**config)


if __name__ == "__main__":
    main()
