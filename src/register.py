"""把自定义模块注入 ultralytics.nn.tasks，使模型 YAML 和权重加载都能识别。

训练与评估入口都必须在导入 yolov8/ultralytics 之后、构建/加载模型之前 import 本模块。
"""

from __future__ import annotations

import ultralytics.nn.tasks as tasks

from src.modules import CAA, CBAM, EMA

MODULES = {"EMA": EMA, "CBAM": CBAM, "CAA": CAA}


def register() -> None:
    for name, module in MODULES.items():
        setattr(tasks, name, module)


register()

__all__ = ["EMA", "CBAM", "CAA"]
