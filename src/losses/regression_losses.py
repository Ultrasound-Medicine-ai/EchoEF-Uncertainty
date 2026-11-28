from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F


def ef_bucket_from_value(ef: torch.Tensor) -> torch.Tensor:
    """Map EF values into clinical buckets.

    bucket 0: EF < 40
    bucket 1: 40 <= EF < 50
    bucket 2: EF >= 50
    """
    return torch.where(ef < 40, 0, torch.where(ef < 50, 1, 2)).long()


class VolumeConsistencyLoss(torch.nn.Module):
    def forward(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        pred_sv_formula = out["pred_edv"] - out["pred_esv"]
        pred_ef_formula = 100.0 * pred_sv_formula / out["pred_edv"].clamp_min(1e-6)
        return F.smooth_l1_loss(out["pred_sv"], pred_sv_formula) + F.smooth_l1_loss(
            out["pred_ef"], pred_ef_formula
        )


def _get_ef_regression_weights(
    gt_ef: torch.Tensor,
    weights: Mapping[str, Any],
) -> torch.Tensor:
    """Build per-sample EF-regression weights from config.

    Expected yaml:
        loss:
          ef_regression_bucket_weights:
            low: 2.0
            mid: 1.5
            preserved: 1.0
    """
    bucket_weights = weights.get("ef_regression_bucket_weights", None)
    if bucket_weights is None:
        return torch.ones_like(gt_ef, dtype=gt_ef.dtype, device=gt_ef.device)

    ef_bucket = ef_bucket_from_value(gt_ef)
    ef_weight = torch.ones_like(gt_ef, dtype=gt_ef.dtype, device=gt_ef.device)

    low_w = float(bucket_weights.get("low", 1.0))
    mid_w = float(bucket_weights.get("mid", 1.0))
    preserved_w = float(bucket_weights.get("preserved", 1.0))

    ef_weight = torch.where(ef_bucket == 0, torch.full_like(ef_weight, low_w), ef_weight)
    ef_weight = torch.where(ef_bucket == 1, torch.full_like(ef_weight, mid_w), ef_weight)
    ef_weight = torch.where(ef_bucket == 2, torch.full_like(ef_weight, preserved_w), ef_weight)
    return ef_weight


def echonet_regression_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    weights: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    if "has_tracing" in batch and batch["has_tracing"].any():
        valid = batch["has_tracing"].bool()
        loss_phase_ed = F.cross_entropy(out["ed_logits"][valid], batch["ed_index_seq"][valid])
        loss_phase_es = F.cross_entropy(out["es_logits"][valid], batch["es_index_seq"][valid])
    else:
        loss_phase_ed = out["ed_logits"].sum() * 0.0
        loss_phase_es = out["es_logits"].sum() * 0.0

    loss_edv = F.smooth_l1_loss(out["pred_edv"], batch["edv"])
    loss_esv = F.smooth_l1_loss(out["pred_esv"], batch["esv"])
    loss_sv = F.smooth_l1_loss(out["pred_sv"], batch["sv"])

    # Only EF regression is bucket-weighted here.
    # This targets the current failure mode: EF < 40 and 40 <= EF < 50 cases
    # are easier to be pulled back toward the normal EF range.
    ef_weight = _get_ef_regression_weights(batch["gt_ef"], weights)
    loss_ef_each = F.smooth_l1_loss(out["pred_ef"], batch["gt_ef"], reduction="none")
    loss_ef = (loss_ef_each * ef_weight).mean()

    ef_bucket = ef_bucket_from_value(batch["gt_ef"])
    loss_bucket = F.cross_entropy(out["ef_bucket_logits"], ef_bucket)

    losses = {
        "loss_edv": loss_edv,
        "loss_esv": loss_esv,
        "loss_sv": loss_sv,
        "loss_ef": loss_ef,
        "loss_phase_ed": loss_phase_ed,
        "loss_phase_es": loss_phase_es,
        "loss_bucket": loss_bucket,
    }

    total = (
        weights.get("regression_weight", 1.0)
        * (losses["loss_edv"] + losses["loss_esv"] + losses["loss_sv"] + losses["loss_ef"])
        + weights.get("phase_ce_weight", 0.2) * (losses["loss_phase_ed"] + losses["loss_phase_es"])
        + weights.get("bucket_ce_weight", 0.5) * losses["loss_bucket"]
    )

    return total, {k: float(v.detach().cpu()) for k, v in losses.items()}