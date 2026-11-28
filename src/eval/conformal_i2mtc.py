from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _qhat(scores: np.ndarray, alpha: float) -> float:
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        return float("nan")
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def _ensure_pred_bucket(df: pd.DataFrame, pred_col: str) -> pd.Series:
    if "pred_bucket" in df.columns:
        return pd.to_numeric(df["pred_bucket"], errors="coerce").fillna(2).astype(int).clip(0, 2)
    pred = pd.to_numeric(df[pred_col], errors="coerce")
    return pd.Series(np.where(pred < 40, 0, np.where(pred < 50, 1, 2)), index=df.index).astype(int)


def _metrics(df: pd.DataFrame, pred_col: str, gt_col: str, lo_col: str, hi_col: str) -> dict:
    gt = pd.to_numeric(df[gt_col], errors="coerce")
    pred = pd.to_numeric(df[pred_col], errors="coerce")
    lo = pd.to_numeric(df[lo_col], errors="coerce")
    hi = pd.to_numeric(df[hi_col], errors="coerce")
    valid = gt.notna() & pred.notna() & lo.notna() & hi.notna()
    out = {
        "n": int(valid.sum()),
        "mae": float((gt[valid] - pred[valid]).abs().mean()),
        "coverage": float(((lo[valid] <= gt[valid]) & (gt[valid] <= hi[valid])).mean()),
        "mean_width": float((hi[valid] - lo[valid]).mean()),
    }
    for t in [40, 50]:
        decide_low = hi[valid] < t
        decide_high = lo[valid] >= t
        defer = ~(decide_low | decide_high)
        gt_low = gt[valid] < t
        correct = ((decide_low & gt_low) | (decide_high & (~gt_low)))
        actionable = decide_low | decide_high
        out[f"triage_{t}_defer_rate"] = float(defer.mean())
        out[f"triage_{t}_actionable_rate"] = float(actionable.mean())
        out[f"triage_{t}_actionable_accuracy"] = float(correct[actionable].mean()) if actionable.any() else float("nan")

    bucket = _ensure_pred_bucket(df, pred_col)
    for b, name in [(0, "pred_low"), (1, "pred_mid"), (2, "pred_preserved")]:
        m = valid & (bucket == b)
        if m.any():
            out[f"{name}_n"] = int(m.sum())
            out[f"{name}_coverage"] = float(((lo[m] <= gt[m]) & (gt[m] <= hi[m])).mean())
            out[f"{name}_mean_width"] = float((hi[m] - lo[m]).mean())
    return out


def _base_scores_and_scales(
    calib: pd.DataFrame,
    target: pd.DataFrame,
    method: str,
    pred_col: str,
    gt_col: str,
    sigma_col: str,
    difficulty_col: str | None,
    beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1e-6
    c_gt = pd.to_numeric(calib[gt_col], errors="coerce")
    c_pred = pd.to_numeric(calib[pred_col], errors="coerce")
    resid = (c_gt - c_pred).abs().to_numpy()
    method = method.lower()

    if method == "u0":
        scale_c = np.ones(len(calib), dtype=float)
        scale_t = np.ones(len(target), dtype=float)
        return resid / scale_c, scale_c, scale_t

    if sigma_col not in calib.columns or sigma_col not in target.columns:
        raise ValueError(f"sigma_col={sigma_col} not found in calibration/target CSV")
    c_sigma = pd.to_numeric(calib[sigma_col], errors="coerce").clip(lower=eps)
    t_sigma = pd.to_numeric(target[sigma_col], errors="coerce").fillna(c_sigma.median()).clip(lower=eps)
    scale_c = c_sigma.to_numpy()
    scale_t = t_sigma.to_numpy()

    if method == "u2":
        if not difficulty_col or difficulty_col not in calib.columns or difficulty_col not in target.columns:
            raise ValueError("U2 requires --difficulty_col present in both CSV files")
        c_diff = pd.to_numeric(calib[difficulty_col], errors="coerce").fillna(0.0)
        t_diff = pd.to_numeric(target[difficulty_col], errors="coerce").fillna(0.0)
        mu = float(c_diff.mean())
        sd = float(c_diff.std() or 1.0)
        c_z = ((c_diff - mu) / sd).clip(-3, 3).to_numpy()
        t_z = ((t_diff - mu) / sd).clip(-3, 3).to_numpy()
        scale_c = scale_c * (1.0 + beta * np.maximum(c_z, 0.0))
        scale_t = scale_t * (1.0 + beta * np.maximum(t_z, 0.0))

    return resid / np.maximum(scale_c, eps), scale_c, scale_t


def conformalize(
    calib: pd.DataFrame,
    target: pd.DataFrame,
    method: str,
    alpha: float,
    pred_col: str,
    gt_col: str,
    sigma_col: str,
    difficulty_col: str | None,
    prefix: str,
    beta: float,
    stratify_col: str = "pred_bucket",
    min_group_n: int = 80,
    shrinkage: float = 0.5,
) -> tuple[pd.DataFrame, dict]:
    method = method.lower()
    base_method = "u1" if method == "stratified" else method
    scores, _, scale_t = _base_scores_and_scales(calib, target, base_method, pred_col, gt_col, sigma_col, difficulty_col, beta)

    out = target.copy()
    pred = pd.to_numeric(target[pred_col], errors="coerce").to_numpy()

    if method != "stratified":
        q = _qhat(scores, alpha)
        width = q * np.maximum(scale_t, 1e-6)
        metrics = {"method": method, "alpha": alpha, "qhat": q, "sigma_col": sigma_col, "difficulty_col": difficulty_col or "", "beta": beta}
    else:
        calib_group = calib[stratify_col] if stratify_col in calib.columns else _ensure_pred_bucket(calib, pred_col)
        target_group = target[stratify_col] if stratify_col in target.columns else _ensure_pred_bucket(target, pred_col)
        calib_group = pd.Series(calib_group).astype(str).reset_index(drop=True)
        target_group = pd.Series(target_group).astype(str).reset_index(drop=True)

        pooled_q = _qhat(scores, alpha)
        q_by_group: dict[str, float] = {}
        n_by_group: dict[str, int] = {}
        for g in sorted(calib_group.dropna().unique()):
            idx = (calib_group == g).to_numpy()
            n = int(idx.sum())
            n_by_group[str(g)] = n
            if n >= int(min_group_n):
                qg_raw = _qhat(scores[idx], alpha)
                qg = float(shrinkage) * qg_raw + (1.0 - float(shrinkage)) * pooled_q
            else:
                qg = pooled_q
            q_by_group[str(g)] = float(qg)

        q_row = target_group.map(q_by_group).fillna(pooled_q).astype(float).to_numpy()
        width = q_row * np.maximum(scale_t, 1e-6)
        metrics = {
            "method": method,
            "base_method": base_method,
            "alpha": alpha,
            "pooled_qhat": pooled_q,
            "qhat_by_group": q_by_group,
            "n_by_group": n_by_group,
            "stratify_col": stratify_col,
            "min_group_n": min_group_n,
            "shrinkage": shrinkage,
            "sigma_col": sigma_col,
            "difficulty_col": difficulty_col or "",
            "beta": beta,
        }

    lo_col = f"{prefix}_low"
    hi_col = f"{prefix}_high"
    out[lo_col] = pred - width
    out[hi_col] = pred + width
    out[f"{prefix}_width"] = 2 * width
    out[f"{prefix}_cross_40"] = (out[lo_col] <= 40) & (40 <= out[hi_col])
    out[f"{prefix}_cross_50"] = (out[lo_col] <= 50) & (50 <= out[hi_col])
    metrics.update(_metrics(out, pred_col, gt_col, lo_col, hi_col))
    return out, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration_csv", required=True)
    ap.add_argument("--target_csv", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--method", default="u1", choices=["u0", "u1", "u2", "stratified"])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--pred_col", default="pred_ef")
    ap.add_argument("--gt_col", default="gt_ef")
    ap.add_argument("--sigma_col", default="sigma_ef")
    ap.add_argument("--difficulty_col", default="branch_disagreement")
    ap.add_argument("--prefix", default="ef_interval_cp")
    ap.add_argument("--beta", type=float, default=0.25)
    ap.add_argument("--stratify_col", default="pred_bucket")
    ap.add_argument("--min_group_n", type=int, default=80)
    ap.add_argument("--shrinkage", type=float, default=0.5)
    args = ap.parse_args()
    calib = pd.read_csv(args.calibration_csv)
    target = pd.read_csv(args.target_csv)
    out, metrics = conformalize(
        calib=calib,
        target=target,
        method=args.method,
        alpha=args.alpha,
        pred_col=args.pred_col,
        gt_col=args.gt_col,
        sigma_col=args.sigma_col,
        difficulty_col=args.difficulty_col,
        prefix=args.prefix,
        beta=args.beta,
        stratify_col=args.stratify_col,
        min_group_n=args.min_group_n,
        shrinkage=args.shrinkage,
    )
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False, encoding="utf-8")
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
