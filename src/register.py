"""Inject custom modules into ultralytics.nn.tasks so model YAML and weight loading can resolve them.

Both training and evaluation entry points must import this module after importing yolov8/ultralytics
and before building/loading the model.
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
