from __future__ import annotations

import torch
import torch.nn.functional as F


def ef_bucket_from_value(ef: torch.Tensor) -> torch.Tensor:
    return torch.where(ef < 40, 0, torch.where(ef < 50, 1, 2)).long()


def ordinal_targets_from_ef(ef: torch.Tensor) -> torch.Tensor:
    # logits are P(EF < 40), P(EF < 50)
    return torch.stack([(ef < 40).float(), (ef < 50).float()], dim=1)


def stage1_ef_adapt_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], weights: dict[str, float]) -> tuple[torch.Tensor, dict[str, float]]:
    gt_ef = batch["gt_ef"]
    bucket = ef_bucket_from_value(gt_ef)
    ordinal_targets = ordinal_targets_from_ef(gt_ef)

    losses: dict[str, torch.Tensor] = {
        "loss_ef": F.smooth_l1_loss(out["pred_ef"], gt_ef),
        "loss_ordinal": F.binary_cross_entropy_with_logits(out["ordinal_logits"], ordinal_targets),
        "loss_bucket": F.cross_entropy(out["ef_bucket_logits"], bucket, label_smoothing=float(weights.get("label_smoothing", 0.0))),
        "loss_prototype": F.cross_entropy(out["prototype_logits"] / float(weights.get("prototype_temperature", 0.2)), bucket, label_smoothing=float(weights.get("label_smoothing", 0.0))),
    }

    if "has_tracing" in batch and batch["has_tracing"].any():
        valid = batch["has_tracing"].bool()
        losses["loss_phase_ed"] = F.cross_entropy(out["ed_logits"][valid], batch["ed_index_seq"][valid], label_smoothing=float(weights.get("label_smoothing", 0.0)))
        losses["loss_phase_es"] = F.cross_entropy(out["es_logits"][valid], batch["es_index_seq"][valid], label_smoothing=float(weights.get("label_smoothing", 0.0)))
    else:
        losses["loss_phase_ed"] = out["ed_logits"].sum() * 0.0
        losses["loss_phase_es"] = out["es_logits"].sum() * 0.0

    total = (
        weights.get("ef_regression_weight", 1.0) * losses["loss_ef"]
        + weights.get("ordinal_weight", 0.5) * losses["loss_ordinal"]
        + weights.get("bucket_ce_weight", 0.2) * losses["loss_bucket"]
        + weights.get("phase_ce_weight", 0.2) * (losses["loss_phase_ed"] + losses["loss_phase_es"])
        + weights.get("prototype_weight", 0.05) * losses["loss_prototype"]
    )
    return total, {k: float(v.detach().cpu()) for k, v in losses.items()}
