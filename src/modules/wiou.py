"""WIoU v3 边界框回归损失（Wise-IoU，动态非单调聚焦）。

参考：
    Tong et al., "Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing
    Mechanism", arXiv:2301.10051, 官方实现 Instinct323/wiou。

实现要点：
    1. 距离注意力：L_WIoU = (1 - IoU) * exp(rho2 / c2)
       rho2 = 预测框与目标框中心点距离平方；c2 = 最小包围框对角线平方。
    2. 动态非单调聚焦（v3）：维护 IoU 运行均值 iou_mean，
       beta = iou / iou_mean，alpha = delta * gamma ** (beta - delta)，
       scale = beta / alpha，loss *= scale。
    3. 状态（iou_mean）为每个损失实例独立持有，避免跨实验串扰。
    4. 对 beta / exp / 除法做 clamp 与 eps 保护，保证 AMP 下数值稳定。

只在训练期生效；验证/推理仍走标准指标，不影响可比性。
"""

from __future__ import annotations

import torch
from torch import nn

from ultralytics.utils.loss import DFLoss, v8DetectionLoss
from ultralytics.utils.tal import bbox2dist


def wiou_distance(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7):
    """返回 (iou, rho2, c2)，box1/box2 为 [N,4] xyxy，逐对计算。"""
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, dim=-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, dim=-1)

    inter_x1 = torch.maximum(b1_x1, b2_x1)
    inter_y1 = torch.maximum(b1_y1, b2_y1)
    inter_x2 = torch.minimum(b1_x2, b2_x2)
    inter_y2 = torch.minimum(b1_y2, b2_y2)
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = area1 + area2 - inter + eps
    iou = inter / union

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw * cw + ch * ch + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4.0
    return iou, rho2, c2


class WIoUBboxLoss(nn.Module):
    """与 ultralytics BboxLoss 同签名，仅把 IoU 项替换为 WIoU v3。"""

    def __init__(self, reg_max: int = 16, gamma: float = 1.9, delta: float = 3.0,
                 momentum: float | None = None) -> None:
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.gamma = gamma
        self.delta = delta
        # 官方默认：iou_mean 每 7000 步衰减一半
        self.momentum = momentum if momentum is not None else (1.0 - 0.5 ** (1.0 / 7000.0))
        self.register_buffer("iou_mean", torch.tensor(1.0))

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fg_mask = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_mask].sum(-1, keepdim=True)

        iou, rho2, c2 = wiou_distance(pred_bboxes[fg_mask], target_bboxes[fg_mask])

        # 更新 IoU 运行均值（只在训练时；eval 下不更新）
        if self.training:
            with torch.no_grad():
                self.iou_mean.mul_(1.0 - self.momentum).add_(
                    self.momentum * float(iou.detach().mean().clamp(min=0, max=1).item())
                )

        beta = (iou.detach() / (self.iou_mean + 1e-7)).clamp(min=0, max=10)
        alpha = self.delta * torch.pow(self.gamma, beta - self.delta)
        scale = beta / alpha.clamp(min=1e-6)

        penalty = torch.exp((rho2 / c2).clamp(max=6))  # 截断防止 AMP 溢出
        loss_iou = ((1.0 - iou) * penalty * scale * weight).sum() / target_scores_sum

        # DFL loss（与原版 BboxLoss 完全一致）
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max),
                                     target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2].div_(imgsz[1])
            target_ltrb[..., 1::2].div_(imgsz[0])
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2].div_(imgsz[1])
            pred_dist[..., 1::2].div_(imgsz[0])
            loss_dfl = (
                torch.nn.functional.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none")
                .mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


class WIoUDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss 的 WIoU 版本：仅替换 self.bbox_loss，其余逻辑继承。"""

    def __init__(self, model, gamma: float = 1.9, delta: float = 3.0) -> None:
        super().__init__(model)
        device = next(model.parameters()).device
        reg_max = self.reg_max
        self.bbox_loss = WIoUBboxLoss(reg_max, gamma=gamma, delta=delta).to(device)
