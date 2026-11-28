from __future__ import annotations

import torch
import torch.nn.functional as F


class ClinicalAsymmetricLoss(torch.nn.Module):
    def __init__(self, margin: float = 2.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, pred_ef: torch.Tensor, gt_ef: torch.Tensor) -> torch.Tensor:
        hfref_miss = (gt_ef < 40).float() * F.relu(pred_ef - 40 + self.margin)
        borderline_to_normal = ((gt_ef >= 40) & (gt_ef < 50)).float() * F.relu(pred_ef - 50 + self.margin)
        return (hfref_miss + borderline_to_normal).mean()
