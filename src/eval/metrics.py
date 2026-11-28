from __future__ import annotations

import numpy as np
import pandas as pd


def ef_bucket_array(x: np.ndarray) -> np.ndarray:
    return np.where(x < 40, 0, np.where(x < 50, 1, 2))


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, col in [("EDV", "edv"), ("ESV", "esv"), ("SV", "sv"), ("EF", "ef")]:
        gt = pd.to_numeric(df[f"gt_{col}"], errors="coerce")
        pred = pd.to_numeric(df[f"pred_{col}"], errors="coerce")
        out[f"MAE_{name}"] = float((gt - pred).abs().mean())
    gt_ef = pd.to_numeric(df["gt_ef"], errors="coerce")
    pred_ef = pd.to_numeric(df["pred_ef"], errors="coerce")
    masks = {
        "EF_lt_40_MAE": gt_ef < 40,
        "EF_40_50_MAE": (gt_ef >= 40) & (gt_ef < 50),
        "EF_ge_50_MAE": gt_ef >= 50,
    }
    for key, mask in masks.items():
        out[key] = float((gt_ef[mask] - pred_ef[mask]).abs().mean()) if mask.any() else float("nan")
    out["HFrEF_miss_rate"] = float(((gt_ef < 40) & (pred_ef >= 40)).sum() / max((gt_ef < 40).sum(), 1))
    out["borderline_to_normal_rate"] = float((((gt_ef >= 40) & (gt_ef < 50)) & (pred_ef >= 50)).sum() / max(((gt_ef >= 40) & (gt_ef < 50)).sum(), 1))
    out["EF_bucket_accuracy"] = float((ef_bucket_array(gt_ef.to_numpy()) == ef_bucket_array(pred_ef.to_numpy())).mean())
    if {"ef_interval_low", "ef_interval_high"}.issubset(df.columns):
        lo = pd.to_numeric(df["ef_interval_low"], errors="coerce")
        hi = pd.to_numeric(df["ef_interval_high"], errors="coerce")
        valid = gt_ef.notna() & lo.notna() & hi.notna()
        out["EF_interval_coverage"] = float(((lo[valid] <= gt_ef[valid]) & (gt_ef[valid] <= hi[valid])).mean()) if valid.any() else float("nan")
        out["mean_EF_interval_width"] = float((hi[valid] - lo[valid]).mean()) if valid.any() else float("nan")
        out["interval_cross_40_rate"] = float(pd.Series(df.get("interval_cross_40", False)).astype(bool).mean())
        out["interval_cross_50_rate"] = float(pd.Series(df.get("interval_cross_50", False)).astype(bool).mean())
        for label, mask in [("low", gt_ef < 40), ("mid", (gt_ef >= 40) & (gt_ef < 50)), ("preserved", gt_ef >= 50)]:
            m = valid & mask
            out[f"EF_interval_coverage_{label}"] = float(((lo[m] <= gt_ef[m]) & (gt_ef[m] <= hi[m])).mean()) if m.any() else float("nan")
    return out
