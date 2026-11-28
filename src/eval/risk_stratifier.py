from __future__ import annotations


def risk_decision(pred_ef: float, sigma_ef: float | None = None, max_prob: float | None = None) -> str:
    if sigma_ef is not None and sigma_ef > 12:
        return "uncertain / defer"
    if max_prob is not None and max_prob < 0.45:
        return "uncertain / defer"
    if pred_ef < 40:
        return "HFrEF imaging-risk"
    if pred_ef < 50:
        return "HFmrEF imaging-risk"
    return "preserved-EF low systolic-risk"


def failure_type(gt_ef: float, pred_ef: float, abs_err_ef: float) -> str:
    if gt_ef < 40 <= pred_ef:
        return "HFrEF_miss"
    if 40 <= gt_ef < 50 <= pred_ef:
        return "borderline_to_normal"
    if abs_err_ef >= 15:
        return "severe_ef_error"
    return ""
