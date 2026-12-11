"""统一训练入口：读取 YAML 配置，命令行参数优先覆盖。"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml
import torch
from ultralytics import YOLO

import src.register  # noqa: F401 注入自定义模块（EMA）


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO 训练入口")
    parser.add_argument("--config", default="configs/train_baseline.yaml")
    parser.add_argument("--model", help="模型路径或模型 YAML")
    parser.add_argument("--data", help="数据集配置")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", help="0 / mps / cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--project", help="输出根目录")
    parser.add_argument("--name", help="本次实验名称")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--iou-loss", dest="iou_loss", help="WIoU 等自定义框回归损失，仅训练期生效")
    parser.add_argument(
        "--init-weights",
        dest="init_weights",
        help="从 .pt 迁移形状匹配的预训练层；模型结构仍由 --model 指定的 YAML 决定",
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
        # 只按形状匹配迁移（backbone/neck + BN 统计量）；Detect 头整体保持随机初始化。
        # 不用 model.load()——它会按 .pt 重建 Detect 头（81 类宽度），破坏等宽口径。
        # 迁移后必须保存为临时 .pt 再以 checkpoint 方式重新加载：ultralytics 的 trainer
        # 在 self.ckpt 为空时会从 args.model（yaml）重建模型，丢掉内存里的权重。
        ckpt = torch.load(init_weights, map_location="cpu", weights_only=False)
        src_model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        src = src_model.float().state_dict()
        dst = model.model.state_dict()
        head_prefix = f"model.{len(model.model.model) - 1}."  # Detect 层整体保持随机初始化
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
