import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_CANDIDATES = [
    # prediction outputs
    "pred_edv", "pred_esv", "pred_sv", "pred_ef",
    "aux_pred_ef",
    "pooled_edv", "pooled_esv", "pooled_ef",
    "curve_edv", "curve_esv", "curve_ef",

    # branch / gate / phase features
    "hybrid_alpha",
    "hybrid_gate_edv", "hybrid_gate_esv",
    "branch_disagreement",
    "phase_attention_entropy",
    "phase_beta",
    "prob_low", "prob_mid", "prob_preserved",
    "pred_ed_index", "pred_es_index",
    "sigma_ef",
    "clip_ef_std", "clip_edv_std", "clip_esv_std",
    "ed_weight_entropy", "es_weight_entropy",
    "phase_confidence",
    "uncertainty_difficulty",
    "self_curve_disagreement",
    "localization_gate_edv", "localization_gate_esv",
    "spatial_entropy",
    "phase_selection_temperature",
    "volume_curve_range",
    "volume_curve_smoothness",

    # video metadata, not ground-truth labels
    "frame_count", "fps",
]


def finite_sample_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        raise ValueError("No finite conformal scores.")
    scores = np.sort(scores)
    n = len(scores)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(scores[k - 1])


def build_features(df):
    out = pd.DataFrame(index=df.index)

    for c in FEATURE_CANDIDATES:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors="coerce")

    # engineered prediction-derived features
    if "pred_ef" in df.columns:
        pred_ef = pd.to_numeric(df["pred_ef"], errors="coerce")
        out["dist_to_40"] = np.abs(pred_ef - 40.0)
        out["dist_to_50"] = np.abs(pred_ef - 50.0)
        out["min_dist_to_threshold"] = np.minimum(out["dist_to_40"], out["dist_to_50"])

    if {"pred_edv", "pred_esv"}.issubset(df.columns):
        pred_edv = pd.to_numeric(df["pred_edv"], errors="coerce")
        pred_esv = pd.to_numeric(df["pred_esv"], errors="coerce")
        out["pred_volume_sum"] = pred_edv + pred_esv
        out["pred_volume_gap"] = pred_edv - pred_esv
        out["pred_esv_edv_ratio"] = pred_esv / np.maximum(pred_edv, 1e-6)

    if {"pooled_ef", "curve_ef"}.issubset(df.columns):
        pooled_ef = pd.to_numeric(df["pooled_ef"], errors="coerce")
        curve_ef = pd.to_numeric(df["curve_ef"], errors="coerce")
        out["abs_pooled_curve_ef_diff"] = np.abs(pooled_ef - curve_ef)

    if {"pred_ef", "pooled_ef"}.issubset(df.columns):
        pred_ef = pd.to_numeric(df["pred_ef"], errors="coerce")
        pooled_ef = pd.to_numeric(df["pooled_ef"], errors="coerce")
        out["abs_final_pooled_ef_diff"] = np.abs(pred_ef - pooled_ef)

    if {"pred_ef", "curve_ef"}.issubset(df.columns):
        pred_ef = pd.to_numeric(df["pred_ef"], errors="coerce")
        curve_ef = pd.to_numeric(df["curve_ef"], errors="coerce")
        out["abs_final_curve_ef_diff"] = np.abs(pred_ef - curve_ef)

    # remove all-empty columns
    out = out.dropna(axis=1, how="all")
    return out


def fit_ridge_log_sigma(X_fit, residual_fit, ridge=1.0):
    y = np.log(np.maximum(np.asarray(residual_fit, dtype=float), 1e-6) + 0.1)

    med = np.nanmedian(X_fit, axis=0)
    X = np.where(np.isfinite(X_fit), X_fit, med)
    scale = np.nanstd(X, axis=0)
    scale[scale < 1e-6] = 1.0

    Xn = (X - med) / scale
    X_aug = np.concatenate([np.ones((Xn.shape[0], 1)), Xn], axis=1)

    reg = np.eye(X_aug.shape[1]) * ridge
    reg[0, 0] = 0.0

    beta = np.linalg.pinv(X_aug.T @ X_aug + reg) @ X_aug.T @ y
    return beta, med, scale


def predict_sigma(X, beta, med, scale):
    X = np.asarray(X, dtype=float)
    X = np.where(np.isfinite(X), X, med)
    Xn = (X - med) / scale
    X_aug = np.concatenate([np.ones((Xn.shape[0], 1)), Xn], axis=1)
    log_sigma = X_aug @ beta
    sigma = np.exp(log_sigma)
    sigma = np.clip(sigma, 0.5, 80.0)
    return sigma


def classify_bucket(gt_ef):
    gt_ef = np.asarray(gt_ef, dtype=float)
    out = np.full(gt_ef.shape, "preserved", dtype=object)
    out[gt_ef < 40] = "low"
    out[(gt_ef >= 40) & (gt_ef < 50)] = "mid"
    return out


def threshold_metrics(gt_ef, low, high, tau):
    gt_pos = gt_ef < tau
    pred_below = high < tau
    pred_above = low >= tau
    actionable = pred_below | pred_above

    if actionable.sum() == 0:
        return {
            f"T{int(tau)}_actionable_n": 0,
            f"T{int(tau)}_deferred_n": int(len(gt_ef)),
            f"T{int(tau)}_defer_rate": 1.0,
            f"T{int(tau)}_actionable_accuracy": None,
            f"T{int(tau)}_sensitivity": None,
            f"T{int(tau)}_specificity": None,
            f"T{int(tau)}_miss_rate": None,
        }

    pred_pos = pred_below
    a = actionable

    acc = np.mean(pred_pos[a] == gt_pos[a])

    pos = gt_pos & a
    neg = (~gt_pos) & a

    sens = np.mean(pred_pos[pos] == 1) if pos.sum() > 0 else None
    spec = np.mean(pred_pos[neg] == 0) if neg.sum() > 0 else None
    miss = 1.0 - sens if sens is not None else None

    return {
        f"T{int(tau)}_actionable_n": int(a.sum()),
        f"T{int(tau)}_deferred_n": int((~a).sum()),
        f"T{int(tau)}_defer_rate": float((~a).mean()),
        f"T{int(tau)}_actionable_accuracy": float(acc),
        f"T{int(tau)}_sensitivity": None if sens is None else float(sens),
        f"T{int(tau)}_specificity": None if spec is None else float(spec),
        f"T{int(tau)}_miss_rate": None if miss is None else float(miss),
    }


def evaluate_intervals(df, low, high):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)

    ok = np.isfinite(gt) & np.isfinite(pred) & np.isfinite(low) & np.isfinite(high)
    gt = gt[ok]
    pred = pred[ok]
    low = low[ok]
    high = high[ok]

    coverage = np.mean((gt >= low) & (gt <= high))
    width = np.mean(high - low)
    abs_err = np.abs(pred - gt)

    bucket = classify_bucket(gt)

    metrics = {
        "n": int(len(gt)),
        "EF_MAE": float(np.mean(abs_err)),
        "coverage": float(coverage),
        "mean_width": float(width),
        "coverage_low": float(np.mean((gt[bucket == "low"] >= low[bucket == "low"]) & (gt[bucket == "low"] <= high[bucket == "low"]))) if np.any(bucket == "low") else None,
        "coverage_mid": float(np.mean((gt[bucket == "mid"] >= low[bucket == "mid"]) & (gt[bucket == "mid"] <= high[bucket == "mid"]))) if np.any(bucket == "mid") else None,
        "coverage_preserved": float(np.mean((gt[bucket == "preserved"] >= low[bucket == "preserved"]) & (gt[bucket == "preserved"] <= high[bucket == "preserved"]))) if np.any(bucket == "preserved") else None,
        "interval_cross_40_rate": float(np.mean((low < 40) & (high >= 40))),
        "interval_cross_50_rate": float(np.mean((low < 50) & (high >= 50))),
    }

    metrics.update(threshold_metrics(gt, low, high, 40.0))
    metrics.update(threshold_metrics(gt, low, high, 50.0))
    return metrics


def run_one_alpha(alpha, val_fit, val_cal, test, feature_cols, out_dir):
    X_fit = build_features(val_fit)[feature_cols].to_numpy(float)
    X_cal = build_features(val_cal)[feature_cols].to_numpy(float)
    X_test = build_features(test)[feature_cols].to_numpy(float)

    fit_resid = np.abs(
        pd.to_numeric(val_fit["gt_ef"], errors="coerce").to_numpy(float)
        - pd.to_numeric(val_fit["pred_ef"], errors="coerce").to_numpy(float)
    )
    cal_resid = np.abs(
        pd.to_numeric(val_cal["gt_ef"], errors="coerce").to_numpy(float)
        - pd.to_numeric(val_cal["pred_ef"], errors="coerce").to_numpy(float)
    )

    beta, med, scale = fit_ridge_log_sigma(X_fit, fit_resid, ridge=1.0)

    sigma_cal = predict_sigma(X_cal, beta, med, scale)
    sigma_test = predict_sigma(X_test, beta, med, scale)

    scores = cal_resid / np.maximum(sigma_cal, 1e-6)
    q_alpha = finite_sample_quantile(scores, alpha)

    pred_test = pd.to_numeric(test["pred_ef"], errors="coerce").to_numpy(float)
    low = pred_test - q_alpha * sigma_test
    high = pred_test + q_alpha * sigma_test

    result = test.copy()
    result["nested_sigma_ef"] = sigma_test
    result["nested_q_alpha"] = q_alpha
    result["nested_ef_interval_low"] = low
    result["nested_ef_interval_high"] = high
    result["nested_interval_width"] = high - low
    result["nested_interval_cross_40"] = (low < 40) & (high >= 40)
    result["nested_interval_cross_50"] = (low < 50) & (high >= 50)

    metrics = evaluate_intervals(result, low, high)
    metrics.update({
        "alpha": float(alpha),
        "q_alpha": float(q_alpha),
        "n_val_fit": int(len(val_fit)),
        "n_val_cal": int(len(val_cal)),
        "n_test": int(len(test)),
        "n_features": int(len(feature_cols)),
        "feature_cols": feature_cols,
    })

    suffix = f"alpha{int(alpha * 1000):03d}"
    csv_path = out_dir / f"nested_conformal_{suffix}.csv"
    json_path = out_dir / f"nested_conformal_metrics_{suffix}.json"

    result.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics, csv_path, json_path


def original_interval_metrics(test):
    if not {"ef_interval_low", "ef_interval_high"}.issubset(test.columns):
        return None

    low = pd.to_numeric(test["ef_interval_low"], errors="coerce").to_numpy(float)
    high = pd.to_numeric(test["ef_interval_high"], errors="coerce").to_numpy(float)
    m = evaluate_intervals(test, low, high)
    m["method"] = "existing_interval_columns"
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fit_frac", type=float, default=0.5)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.10])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(args.val_csv)
    test = pd.read_csv(args.test_csv)

    required = ["gt_ef", "pred_ef"]
    for c in required:
        if c not in val.columns or c not in test.columns:
            raise ValueError(f"Missing required column: {c}")

    # Build feature columns from both VAL and TEST, only numeric / prediction-derived
    val_feat = build_features(val)
    test_feat = build_features(test)

    feature_cols = [c for c in val_feat.columns if c in test_feat.columns]
    if len(feature_cols) == 0:
        raise ValueError("No shared reliability feature columns found.")

    # Deterministic nested split on validation rows
    rng = np.random.RandomState(args.seed)
    idx = np.arange(len(val))
    rng.shuffle(idx)

    n_fit = int(round(len(idx) * args.fit_frac))
    fit_idx = idx[:n_fit]
    cal_idx = idx[n_fit:]

    val_fit = val.iloc[fit_idx].reset_index(drop=True)
    val_cal = val.iloc[cal_idx].reset_index(drop=True)

    split_info = {
        "seed": args.seed,
        "fit_frac": args.fit_frac,
        "n_val_total": int(len(val)),
        "n_val_fit": int(len(val_fit)),
        "n_val_cal": int(len(val_cal)),
        "n_test": int(len(test)),
        "feature_cols": feature_cols,
    }
    (out_dir / "nested_split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    summary_rows = []

    orig = original_interval_metrics(test)
    if orig is not None:
        orig_row = {"method": "existing_interval_columns", "alpha": "unknown"}
        orig_row.update({k: v for k, v in orig.items() if k != "method"})
        summary_rows.append(orig_row)

    for alpha in args.alphas:
        metrics, csv_path, json_path = run_one_alpha(
            alpha=alpha,
            val_fit=val_fit,
            val_cal=val_cal,
            test=test,
            feature_cols=feature_cols,
            out_dir=out_dir,
        )
        row = {"method": "nested_split_valfit_valcal", "alpha": alpha}
        row.update(metrics)
        summary_rows.append(row)

        print("\nSaved:", csv_path)
        print("Saved:", json_path)
        print(json.dumps({k: v for k, v in metrics.items() if k != "feature_cols"}, indent=2))

    summary = pd.DataFrame(summary_rows)
    summary_path = out_dir / "table_nested_vs_original.csv"
    summary.to_csv(summary_path, index=False)

    print("\nSummary saved:", summary_path)
    print(summary[[
        "method", "alpha", "n", "EF_MAE", "coverage", "mean_width",
        "coverage_low", "coverage_mid", "coverage_preserved",
        "interval_cross_40_rate", "interval_cross_50_rate",
        "T40_defer_rate", "T50_defer_rate"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
