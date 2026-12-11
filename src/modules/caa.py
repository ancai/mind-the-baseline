"""CAA (Context Anchor Attention) 模块。

参考 CVPR2024 CAA 的公开实现：
    AvgPool2d(7, 1, 3) -> 1x1 Conv+BN+SiLU -> 1x11 深度可分离卷积 -> 11x1 深度可分离卷积
    -> 1x1 Conv+BN+SiLU -> Sigmoid
使用条形卷积在低参数量下获得大感受野，用于捕捉长距离上下文。
输出为调制后的特征，便于直接插入检测头做同位置对照。
"""

from __future__ import annotations

import torch
from torch import nn


class CAA(nn.Module):
    def __init__(self, channels: int, h_kernel_size: int = 11, v_kernel_size: int = 11) -> None:
        super().__init__()
        self.avg_pool = nn.AvgPool2d(7, 1, 3)
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.h_conv = nn.Conv2d(
            channels, channels, (1, h_kernel_size), stride=1,
            padding=(0, h_kernel_size // 2), groups=channels, bias=False,
        )
        self.v_conv = nn.Conv2d(
            channels, channels, (v_kernel_size, 1), stride=1,
            padding=(v_kernel_size // 2, 0), groups=channels, bias=False,
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.act(self.conv2(self.v_conv(self.h_conv(self.conv1(self.avg_pool(x))))))
        return x * attn
