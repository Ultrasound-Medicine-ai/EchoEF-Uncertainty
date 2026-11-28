from __future__ import annotations

import torch
import torch.nn.functional as F


def ef_bucket_from_value(ef: torch.Tensor) -> torch.Tensor:
    return torch.where(ef < 40, 0, torch.where(ef < 50, 1, 2)).long()


def stage2_structured_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], weights: dict[str, float]) -> tuple[torch.Tensor, dict[str, float]]:
    label_smoothing = float(weights.get("label_smoothing", 0.0))
    if "has_tracing" in batch and batch["has_tracing"].any():
        valid = batch["has_tracing"].bool()
        loss_phase_ed = F.cross_entropy(out["ed_logits"][valid], batch["ed_index_seq"][valid], label_smoothing=label_smoothing)
        loss_phase_es = F.cross_entropy(out["es_logits"][valid], batch["es_index_seq"][valid], label_smoothing=label_smoothing)
    else:
        loss_phase_ed = out["ed_logits"].sum() * 0.0
        loss_phase_es = out["es_logits"].sum() * 0.0

    losses = {
        "loss_edv": F.smooth_l1_loss(out["pred_edv"], batch["edv"]),
        "loss_esv": F.smooth_l1_loss(out["pred_esv"], batch["esv"]),
        "loss_sv": F.smooth_l1_loss(out["pred_sv"], batch["sv"]),
        "loss_ef": F.smooth_l1_loss(out["pred_ef"], batch["gt_ef"]),
        "loss_aux_ef": F.smooth_l1_loss(out["aux_pred_ef"], batch["gt_ef"]),
        "loss_phase_ed": loss_phase_ed,
        "loss_phase_es": loss_phase_es,
        "loss_bucket": F.cross_entropy(out["ef_bucket_logits"], ef_bucket_from_value(batch["gt_ef"]), label_smoothing=label_smoothing),
    }
    total = (
        weights.get("edv_weight", 1.0) * losses["loss_edv"]
        + weights.get("esv_weight", 1.5) * losses["loss_esv"]
        + weights.get("sv_weight", 1.0) * losses["loss_sv"]
        + weights.get("ef_weight", 1.0) * losses["loss_ef"]
        + weights.get("aux_ef_weight", 0.2) * losses["loss_aux_ef"]
        + weights.get("phase_ce_weight", 0.2) * (losses["loss_phase_ed"] + losses["loss_phase_es"])
        + weights.get("bucket_ce_weight", 0.5) * losses["loss_bucket"]
    )
    return total, {k: float(v.detach().cpu()) for k, v in losses.items()}
