from __future__ import annotations

import torch
import torch.nn.functional as F


def ef_bucket_from_value(ef: torch.Tensor) -> torch.Tensor:
    return torch.where(ef < 40, 0, torch.where(ef < 50, 1, 2)).long()


def _finite_mask(x: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(x)


def apply_loss_annealing(weights: dict, epoch: int | None = None) -> dict:
    """Return a copy of loss weights after stage-wise annealing.

    Early stage emphasizes EDV/ESV/SV structured measurement.
    Late stage increases EF-consistency supervision.
    """
    out = dict(weights)
    schedule = out.get("annealing", {})
    if not schedule or not bool(schedule.get("enabled", False)) or epoch is None:
        return out

    switch_epoch = int(schedule.get("switch_epoch", 30))
    ramp_epochs = int(schedule.get("ramp_epochs", 10))
    early = schedule.get("early", {})
    late = schedule.get("late", {})

    if epoch <= switch_epoch:
        alpha = 0.0
    else:
        alpha = min(1.0, float(epoch - switch_epoch) / float(max(1, ramp_epochs)))

    for key in set(early.keys()) | set(late.keys()):
        e = float(early.get(key, out.get(key, 0.0)))
        l = float(late.get(key, out.get(key, e)))
        out[key] = (1.0 - alpha) * e + alpha * l
    return out


def stage2_structured_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    weights: dict[str, float],
    epoch: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = apply_loss_annealing(weights, epoch)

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

    # Optional curve endpoint losses. Useful when decoder_type is hybrid/pooled and
    # we still want the evidence curve to be calibrated to EDV/ESV.
    if "curve_edv" in out:
        losses["loss_curve_edv"] = F.smooth_l1_loss(out["curve_edv"], batch["edv"])
        losses["loss_curve_esv"] = F.smooth_l1_loss(out["curve_esv"], batch["esv"])
    else:
        losses["loss_curve_edv"] = losses["loss_edv"] * 0.0
        losses["loss_curve_esv"] = losses["loss_esv"] * 0.0

    # Physiological order: EDV should be larger than ESV.
    losses["loss_phys_order"] = F.relu(out["pred_esv"] - out["pred_edv"] + float(weights.get("physiology_margin", 1.0))).mean()

    # Relative volume error helps large-volume low-EF cases without oversampling.
    rel_edv = (out["pred_edv"] - batch["edv"]).abs() / batch["edv"].clamp_min(1.0)
    rel_esv = (out["pred_esv"] - batch["esv"]).abs() / batch["esv"].clamp_min(1.0)
    losses["loss_relative_volume"] = 0.5 * (rel_edv.mean() + rel_esv.mean())

    # Scale-stable endpoint supervision. log1p + clamp avoids NaN/Inf and
    # improves EDV/ESV behavior on large-volume cases.
    pred_edv_safe = torch.clamp(out["pred_edv"], min=10.0, max=500.0)
    pred_esv_safe = torch.clamp(out["pred_esv"], min=5.0, max=400.0)
    gt_edv_safe = torch.clamp(batch["edv"], min=10.0, max=500.0)
    gt_esv_safe = torch.clamp(batch["esv"], min=5.0, max=400.0)
    losses["loss_log_volume"] = 0.5 * (
        F.smooth_l1_loss(torch.log1p(pred_edv_safe), torch.log1p(gt_edv_safe))
        + F.smooth_l1_loss(torch.log1p(pred_esv_safe), torch.log1p(gt_esv_safe))
    )

    # Directly constrain ESV/EDV, because EF = 1 - ESV/EDV. This is the most
    # targeted loss for low-EF underestimation and borderline-to-normal drift.
    # Clinically bounded ratio avoids Inf/NaN in the first training epochs and
    # prevents a tiny EDV prediction from dominating the whole multi-task loss.
    pred_edv_ratio_safe = torch.clamp(out["pred_edv"], min=10.0, max=500.0)
    pred_esv_ratio_safe = torch.clamp(out["pred_esv"], min=5.0, max=400.0)
    gt_edv_ratio_safe = torch.clamp(batch["edv"], min=10.0, max=500.0)
    gt_esv_ratio_safe = torch.clamp(batch["esv"], min=5.0, max=400.0)
    pred_volume_ratio = (pred_esv_ratio_safe / pred_edv_ratio_safe).clamp(0.0, 2.0)
    gt_volume_ratio = (gt_esv_ratio_safe / gt_edv_ratio_safe).clamp(0.0, 2.0)
    ratio_err = F.smooth_l1_loss(pred_volume_ratio, gt_volume_ratio, reduction="none")
    low_mask = (batch["gt_ef"] < 40).float()
    ratio_weight_per_sample = 1.0 + float(weights.get("lowef_ratio_extra_weight", 1.0)) * low_mask
    losses["loss_volume_ratio"] = (ratio_err * ratio_weight_per_sample).mean()
    losses["monitor_pred_volume_ratio"] = pred_volume_ratio.detach().mean()
    losses["monitor_gt_volume_ratio"] = gt_volume_ratio.detach().mean()

    # Supervise the self-localized ED/ES branch directly, but keep it auxiliary
    # so the original hybrid/curve path remains a fallback.
    if "self_edv" in out and "self_esv" in out:
        losses["loss_self_endpoint"] = 0.5 * (
            F.smooth_l1_loss(out["self_edv"], batch["edv"])
            + F.smooth_l1_loss(out["self_esv"], batch["esv"])
        ) + 0.25 * F.smooth_l1_loss(out["self_ef"], batch["gt_ef"])
    else:
        losses["loss_self_endpoint"] = out["pred_edv"].sum() * 0.0

    # The learned localization gate should prefer self-localized ED/ES only when
    # ED/ES selection is confident. This makes the gate interpretable for TIM.
    if "phase_confidence" in out and "localization_gate_edv" in out:
        gate_mean = 0.5 * (out["localization_gate_edv"] + out["localization_gate_esv"])
        losses["loss_phase_gate"] = F.smooth_l1_loss(gate_mean, out["phase_confidence"].detach())
    else:
        losses["loss_phase_gate"] = out["pred_edv"].sum() * 0.0

    # Late, low-weight asymmetric clinical risk: reduce HFrEF false negatives
    # without pulling every normal EF prediction downward.
    if epoch is None:
        lowef_ramp = 0.0
    else:
        start = int(weights.get("lowef_risk_start_epoch", 200))
        ramp = int(weights.get("lowef_risk_ramp_epochs", 50))
        lowef_ramp = max(0.0, min(1.0, float(epoch - start) / float(max(1, ramp))))
    lowef_pred = out["pred_ef"]
    gt_ef = batch["gt_ef"]
    low_fn = F.relu(lowef_pred - float(weights.get("lowef_safe_upper", 39.0))) * (gt_ef < 40).float()
    preserved_fp = F.relu(float(weights.get("preserved_safe_lower", 48.0)) - lowef_pred) * (gt_ef >= 50).float()
    losses["loss_lowef_asym"] = lowef_ramp * (low_fn.mean() + 0.5 * preserved_fp.mean())

    # Area-ratio supervision from EchoNet manual tracing. This does not claim to
    # predict true 3D volume; it aligns ED/ES relative evidence with 2D LV area change.
    if "area_ratio_es_ed" in batch:
        valid_area = batch.get("has_tracing", torch.ones_like(batch["gt_ef"], dtype=torch.bool)).bool() & _finite_mask(batch["area_ratio_es_ed"])
        if valid_area.any():
            pred_ratio = (pred_esv_ratio_safe / pred_edv_ratio_safe).clamp(0.0, 2.0)
            losses["loss_area_ratio"] = F.smooth_l1_loss(pred_ratio[valid_area], batch["area_ratio_es_ed"][valid_area].clamp(0.0, 2.0))
        else:
            losses["loss_area_ratio"] = out["pred_edv"].sum() * 0.0
    else:
        losses["loss_area_ratio"] = out["pred_edv"].sum() * 0.0

    # Smooth volume-evidence trajectory. This is a learned evidence curve, so the
    # constraint is soft and only discourages jitter.
    if "volume_curve" in out and out["volume_curve"].ndim == 2 and out["volume_curve"].shape[1] > 2:
        dv = out["volume_curve"][:, 1:] - out["volume_curve"][:, :-1]
        ddv = dv[:, 1:] - dv[:, :-1]
        losses["loss_curve_smooth"] = dv.abs().mean() + 0.5 * ddv.abs().mean()
    else:
        losses["loss_curve_smooth"] = out["pred_edv"].sum() * 0.0

    # EF range: the output is clamped for reporting, but this keeps raw EF sane.
    raw_ef = 100.0 * (pred_edv_ratio_safe - pred_esv_ratio_safe) / pred_edv_ratio_safe
    losses["loss_ef_range"] = (F.relu(-raw_ef) + F.relu(raw_ef - 100.0)).mean()

    # Keep branches weakly calibrated but preserve disagreement as an uncertainty feature.
    if "pooled_ef" in out and "curve_ef" in out:
        losses["loss_branch_consistency"] = torch.abs(out["pooled_ef"] - out["curve_ef"]).mean()
    else:
        losses["loss_branch_consistency"] = out["pred_ef"].sum() * 0.0

    total = (
        weights.get("edv_weight", 1.0) * losses["loss_edv"]
        + weights.get("esv_weight", 1.5) * losses["loss_esv"]
        + weights.get("sv_weight", 1.0) * losses["loss_sv"]
        + weights.get("ef_weight", 1.0) * losses["loss_ef"]
        + weights.get("aux_ef_weight", 0.2) * losses["loss_aux_ef"]
        + weights.get("phase_ce_weight", 0.2) * (losses["loss_phase_ed"] + losses["loss_phase_es"])
        + weights.get("bucket_ce_weight", 0.5) * losses["loss_bucket"]
        + weights.get("curve_edv_weight", 0.0) * losses["loss_curve_edv"]
        + weights.get("curve_esv_weight", 0.0) * losses["loss_curve_esv"]
        + weights.get("physiology_order_weight", 0.0) * losses["loss_phys_order"]
        + weights.get("relative_volume_weight", 0.0) * losses["loss_relative_volume"]
        + weights.get("log_volume_weight", 0.25) * losses["loss_log_volume"]
        + weights.get("volume_ratio_weight", 0.8) * losses["loss_volume_ratio"]
        + weights.get("self_endpoint_weight", 0.25) * losses["loss_self_endpoint"]
        + weights.get("phase_gate_weight", 0.05) * losses["loss_phase_gate"]
        + weights.get("lowef_asym_weight", 0.08) * losses["loss_lowef_asym"]
        + weights.get("area_ratio_weight", 0.0) * losses["loss_area_ratio"]
        + weights.get("curve_smooth_weight", 0.0) * losses["loss_curve_smooth"]
        + weights.get("ef_range_weight", 0.0) * losses["loss_ef_range"]
        + weights.get("branch_consistency_weight", 0.0) * losses["loss_branch_consistency"]
    )
    return total, {k: float(v.detach().cpu()) for k, v in losses.items()}
