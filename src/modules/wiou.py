"""WIoU v3 bounding box regression loss (Wise-IoU, dynamic non-monotonic focusing).

Reference:
    Tong et al., "Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing
    Mechanism", arXiv:2301.10051, official implementation Instinct323/wiou.

Implementation notes:
    1. Distance attention: L_WIoU = (1 - IoU) * exp(rho2 / c2)
       rho2 = squared distance between predicted and target box centres; c2 = squared diagonal of the smallest enclosing box.
    2. Dynamic non-monotonic focusing (v3): maintain the running mean IoU iou_mean,
       beta = iou / iou_mean, alpha = delta * gamma ** (beta - delta),
       scale = beta / alpha, loss *= scale.
    3. The state (iou_mean) is held per loss instance to avoid cross-experiment interference.
    4. Clamps and eps guards on beta / exp / division keep numerics stable under AMP.

Active only during training; validation/inference still use standard metrics, so comparability is unaffected.
"""

from __future__ import annotations

import torch
from torch import nn

from ultralytics.utils.loss import DFLoss, v8DetectionLoss
from ultralytics.utils.tal import bbox2dist


def wiou_distance(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7):
    """Return (iou, rho2, c2) for box1/box2 as [N,4] xyxy, computed pairwise."""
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
    """Same signature as ultralytics BboxLoss, replacing only the IoU term with WIoU v3."""

    def __init__(self, reg_max: int = 16, gamma: float = 1.9, delta: float = 3.0,
                 momentum: float | None = None) -> None:
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.gamma = gamma
        self.delta = delta
        # Official default: iou_mean decays by half every 7000 steps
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

        # Update the running mean IoU (training only; not updated in eval mode)
        if self.training:
            with torch.no_grad():
                self.iou_mean.mul_(1.0 - self.momentum).add_(
                    self.momentum * float(iou.detach().mean().clamp(min=0, max=1).item())
                )

        beta = (iou.detach() / (self.iou_mean + 1e-7)).clamp(min=0, max=10)
        alpha = self.delta * torch.pow(self.gamma, beta - self.delta)
        scale = beta / alpha.clamp(min=1e-6)

        penalty = torch.exp((rho2 / c2).clamp(max=6))  # clamp to prevent AMP overflow
        loss_iou = ((1.0 - iou) * penalty * scale * weight).sum() / target_scores_sum

        # DFL loss (identical to the original BboxLoss)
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
    """WIoU version of v8DetectionLoss: replaces only self.bbox_loss and inherits the rest."""

    def __init__(self, model, gamma: float = 1.9, delta: float = 3.0) -> None:
        super().__init__(model)
        device = next(model.parameters()).device
        reg_max = self.reg_max
        self.bbox_loss = WIoUBboxLoss(reg_max, gamma=gamma, delta=delta).to(device)
