from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


EPS = 1e-8


def _find_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower:
            return lower[name.lower()]
    if required:
        raise KeyError(f"Cannot find any of columns {candidates}. Existing columns: {list(df.columns)}")
    return None


def _safe_float_array(x: Any, default: float = 0.0) -> np.ndarray:
    arr = pd.to_numeric(x, errors="coerce").to_numpy(dtype=np.float64)
    arr = np.nan_to_num(arr, nan=default, posinf=default, neginf=default)
    return arr


def _parse_json_curve(value: Any, target_len: int | None = None) -> np.ndarray:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        arr = np.zeros((target_len or 1,), dtype=np.float64)
    else:
        try:
            arr = np.asarray(json.loads(str(value)), dtype=np.float64).reshape(-1)
        except Exception:
            arr = np.zeros((target_len or 1,), dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros((target_len or 1,), dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if target_len is not None and arr.size != target_len:
        old = np.linspace(0.0, 1.0, arr.size)
        new = np.linspace(0.0, 1.0, target_len)
        arr = np.interp(new, old, arr)
    return arr.astype(np.float64)


@dataclass
class GPSmoother:
    seq_len: int
    length_scale: float = 0.16
    noise: float = 0.08

    def __post_init__(self) -> None:
        t = np.linspace(0.0, 1.0, self.seq_len, dtype=np.float64)
        d2 = (t[:, None] - t[None, :]) ** 2
        k = np.exp(-0.5 * d2 / max(self.length_scale, 1e-4) ** 2)
        a = k + (self.noise ** 2 + 1e-6) * np.eye(self.seq_len, dtype=np.float64)
        inv_a = np.linalg.pinv(a)
        self.smoother = k @ inv_a
        post_cov = k - k @ inv_a @ k
        self.base_post_std = np.sqrt(np.clip(np.diag(post_cov), 1e-8, None))

    def features(self, y: np.ndarray, prefix: str, ed_idx: int | None = None, es_idx: int | None = None) -> dict[str, float]:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if y.size != self.seq_len:
            y = _parse_json_curve(json.dumps(y.tolist()), target_len=self.seq_len)
        # Normalize only for GP difficulty computation; never feed GP mean back to point prediction.
        y_mean = float(np.mean(y))
        y_std = float(np.std(y) + 1e-6)
        yn = (y - y_mean) / y_std
        gp_mean = self.smoother @ yn
        resid = yn - gp_mean
        resid_abs = np.abs(resid)
        dyn = np.diff(yn)
        d2 = np.diff(yn, n=2) if yn.size > 2 else np.zeros(1)
        fft = np.fft.rfft(yn - np.mean(yn))
        power = np.abs(fft) ** 2
        if power.size > 3 and power.sum() > 1e-8:
            hf_ratio = float(power[max(3, power.size // 4):].sum() / power.sum())
        else:
            hf_ratio = 0.0
        # Residual-scaled posterior std is used as a case-specific GP difficulty proxy.
        resid_scale = float(np.sqrt(np.mean(resid ** 2) + 1e-8))
        post_std = self.base_post_std * (1.0 + resid_scale)

        def local_stat(idx: int | None, arr: np.ndarray, radius: int = 2) -> float:
            if idx is None or idx < 0 or idx >= arr.size:
                return float(np.mean(arr))
            lo = max(0, int(idx) - radius)
            hi = min(arr.size, int(idx) + radius + 1)
            return float(np.mean(arr[lo:hi]))

        return {
            f"gp_{prefix}_resid_mean": float(np.mean(resid_abs)),
            f"gp_{prefix}_resid_max": float(np.max(resid_abs)),
            f"gp_{prefix}_post_std_mean": float(np.mean(post_std)),
            f"gp_{prefix}_post_std_max": float(np.max(post_std)),
            f"gp_{prefix}_ed_unc": local_stat(ed_idx, post_std),
            f"gp_{prefix}_es_unc": local_stat(es_idx, post_std),
            f"gp_{prefix}_jitter_l1": float(np.mean(np.abs(dyn))) if dyn.size else 0.0,
            f"gp_{prefix}_jitter_l2": float(np.mean(np.abs(d2))) if d2.size else 0.0,
            f"gp_{prefix}_hf_ratio": hf_ratio,
            f"gp_{prefix}_range": float(np.max(y) - np.min(y)),
        }


def add_gp_features(df: pd.DataFrame, seq_len: int = 64, length_scale: float = 0.16, noise: float = 0.08) -> pd.DataFrame:
    df = df.copy()
    smoother = GPSmoother(seq_len=seq_len, length_scale=length_scale, noise=noise)
    ed_idx_col = _find_col(df, ["pred_ed_index"], required=False)
    es_idx_col = _find_col(df, ["pred_es_index"], required=False)

    rows: list[dict[str, float]] = []
    for _, row in df.iterrows():
        ed_idx = int(row[ed_idx_col]) if ed_idx_col is not None and pd.notna(row[ed_idx_col]) else None
        es_idx = int(row[es_idx_col]) if es_idx_col is not None and pd.notna(row[es_idx_col]) else None
        feats: dict[str, float] = {}
        if "volume_curve_json" in df.columns:
            feats.update(smoother.features(_parse_json_curve(row.get("volume_curve_json"), seq_len), "volume", ed_idx, es_idx))
        if "ed_weights_json" in df.columns:
            feats.update(smoother.features(_parse_json_curve(row.get("ed_weights_json"), seq_len), "edprob", ed_idx, es_idx))
        if "es_weights_json" in df.columns:
            feats.update(smoother.features(_parse_json_curve(row.get("es_weights_json"), seq_len), "esprob", ed_idx, es_idx))
        rows.append(feats)
    gp_df = pd.DataFrame(rows).fillna(0.0)
    for c in gp_df.columns:
        df[c] = gp_df[c].to_numpy(dtype=np.float64)
    # Compact GP difficulty score for reporting and conformal scaling.
    gp_cols = [c for c in df.columns if c.startswith("gp_") and any(k in c for k in ["resid", "post_std", "jitter", "hf_ratio", "_unc"])]
    if gp_cols:
        z = standardize_for_score(df[gp_cols].to_numpy(dtype=np.float64))
        df["gp_dynamic_uncertainty"] = np.nan_to_num(np.maximum(0.0, z).mean(axis=1), nan=0.0)
    else:
        df["gp_dynamic_uncertainty"] = 0.0
    return df


def standardize_for_score(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    med = np.nanmedian(x, axis=0, keepdims=True)
    q75 = np.nanpercentile(x, 75, axis=0, keepdims=True)
    q25 = np.nanpercentile(x, 25, axis=0, keepdims=True)
    scale = np.maximum(q75 - q25, 1e-6)
    return (x - med) / scale


def add_multisource_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    def col(name: str, default: float = 0.0) -> np.ndarray:
        if name in df.columns:
            return _safe_float_array(df[name], default)
        return np.full(n, default, dtype=np.float64)

    phase_conf = np.clip(col("phase_confidence", 0.0), 0.0, 1.0)
    mask_conf = np.clip(col("mask_confidence", 0.0), 0.0, 1.0)
    geom_conf = np.clip(col("geometry_confidence", phase_conf * mask_conf), 0.0, 1.0)
    pred_edv = col("pred_edv", 0.0)
    pred_esv = col("pred_esv", 0.0)
    pred_ef = col("pred_ef", 0.0)

    df["u_phase"] = 1.0 - phase_conf
    df["u_mask"] = 1.0 - mask_conf
    df["u_geometry"] = 1.0 - geom_conf
    df["u_branch"] = np.abs(col("branch_disagreement", 0.0))
    df["u_self_curve"] = np.abs(col("self_curve_disagreement", 0.0))
    df["u_clip"] = np.abs(col("clip_ef_std", 0.0))
    df["u_spatial"] = np.abs(col("spatial_entropy", 0.0))
    df["u_curve_smoothness"] = np.abs(col("volume_curve_smoothness", 0.0))
    # No-leak measurement-ratio inconsistency proxy.
    # Do NOT use tracing-derived area_ratio_es_ed here.
    # This proxy only compares prediction-derived EDV/ESV ratios across branches.
    pred_ratio = col("pred_esv", col("curve_esv", 0.0)) / np.maximum(col("pred_edv", col("curve_edv", 1.0)), 1e-6)
    curve_ratio = col("curve_esv", col("pred_esv", 0.0)) / np.maximum(col("curve_edv", col("pred_edv", 1.0)), 1e-6)
    pooled_ratio = col("pooled_esv", col("pred_esv", 0.0)) / np.maximum(col("pooled_edv", col("pred_edv", 1.0)), 1e-6)
    ratio_inconsistency = 0.5 * np.abs(pred_ratio - curve_ratio) + 0.5 * np.abs(pred_ratio - pooled_ratio)
    df["u_area_ratio_err_proxy"] = np.clip(5.0 * ratio_inconsistency, 0.0, 1.0)
    df["u_large_volume"] = np.clip((pred_edv - 150.0) / 100.0, 0.0, 2.0) + np.clip((pred_esv - 80.0) / 80.0, 0.0, 2.0)
    # Near-threshold uncertainty: cases near 40/50 need tighter caution in reports.
    df["u_threshold_40"] = np.exp(-np.abs(pred_ef - 40.0) / 5.0)
    df["u_threshold_50"] = np.exp(-np.abs(pred_ef - 50.0) / 5.0)
    df["u_gp"] = col("gp_dynamic_uncertainty", 0.0)
    # Human-readable dominant source. This is not used for calibration directly.
    source_map = {
        "phase": df["u_phase"].to_numpy(),
        "geometry": df["u_geometry"].to_numpy(),
        "gp_dynamic": df["u_gp"].to_numpy(),
        "branch_disagreement": df["u_branch"].to_numpy(),
        "clip_sampling": df["u_clip"].to_numpy(),
        "large_volume": df["u_large_volume"].to_numpy(),
    }
    keys = list(source_map.keys())
    vals = np.stack([source_map[k] for k in keys], axis=1)
    df["dominant_uncertainty_source"] = [keys[int(i)] for i in np.argmax(vals, axis=1)]
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    prefixes = ("u_", "gp_")
    cols = [c for c in df.columns if c.startswith(prefixes)]
    # Do not include final interval/coverage outputs if re-running script.
    banned = {"u0_lower", "u0_upper", "u1_lower", "u1_upper", "u2_lower", "u2_upper"}
    return [c for c in cols if c not in banned]


@dataclass
class RidgeSigmaModel:
    coef: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    min_sigma: float
    max_sigma: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        z = (x - self.mean) / self.std
        z = np.concatenate([z, np.ones((z.shape[0], 1), dtype=np.float64)], axis=1)
        log_sigma = z @ self.coef
        sigma = np.exp(np.clip(log_sigma, math.log(self.min_sigma), math.log(self.max_sigma)))
        return np.clip(sigma, self.min_sigma, self.max_sigma)


def fit_ridge_sigma(df: pd.DataFrame, cols: list[str], ridge: float = 1.0, min_sigma: float = 0.5, max_sigma: float = 30.0) -> RidgeSigmaModel:
    pred_col = _find_col(df, ["pred_ef", "EF_pred", "pred_EF"])
    gt_col = _find_col(df, ["gt_ef", "ef", "EF"])
    x = df[cols].to_numpy(dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True) + 1e-6
    z = (x - mean) / std
    z = np.concatenate([z, np.ones((z.shape[0], 1), dtype=np.float64)], axis=1)
    resid = np.abs(_safe_float_array(df[pred_col]) - _safe_float_array(df[gt_col]))
    target = np.log(np.clip(resid, min_sigma, max_sigma))
    eye = np.eye(z.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0
    coef = np.linalg.solve(z.T @ z + ridge * eye, z.T @ target)
    return RidgeSigmaModel(coef=coef, mean=mean, std=std, min_sigma=min_sigma, max_sigma=max_sigma)


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        return 1.0
    q_level = min(1.0, math.ceil((scores.size + 1) * (1.0 - alpha)) / scores.size)
    try:
        return float(np.quantile(scores, q_level, method="higher"))
    except TypeError:
        return float(np.quantile(scores, q_level, interpolation="higher"))


def interval_metrics(df: pd.DataFrame, lower: np.ndarray, upper: np.ndarray, name: str) -> dict[str, float]:
    gt_col = _find_col(df, ["gt_ef", "ef", "EF"])
    pred_col = _find_col(df, ["pred_ef", "EF_pred", "pred_EF"])
    y = _safe_float_array(df[gt_col])
    pred = _safe_float_array(df[pred_col])
    covered = (y >= lower) & (y <= upper)
    low = y < 40.0
    mid = (y >= 40.0) & (y < 50.0)
    preserved = y >= 50.0
    out: dict[str, float] = {
        f"{name}_coverage": float(np.mean(covered)),
        f"{name}_mean_width": float(np.mean(upper - lower)),
        f"{name}_median_width": float(np.median(upper - lower)),
        f"{name}_mae_ef": float(np.mean(np.abs(pred - y))),
        f"{name}_cross_40_rate": float(np.mean((lower <= 40.0) & (upper >= 40.0))),
        f"{name}_cross_50_rate": float(np.mean((lower <= 50.0) & (upper >= 50.0))),
    }
    for label, mask in [("low", low), ("mid", mid), ("preserved", preserved)]:
        if np.any(mask):
            out[f"{name}_coverage_{label}"] = float(np.mean(covered[mask]))
            out[f"{name}_width_{label}"] = float(np.mean((upper - lower)[mask]))
    return out


def triage_metrics(df: pd.DataFrame, lower: np.ndarray, upper: np.ndarray, name: str, thresholds: list[float] = [40.0, 50.0]) -> dict[str, float]:
    gt_col = _find_col(df, ["gt_ef", "ef", "EF"])
    y = _safe_float_array(df[gt_col])
    out: dict[str, float] = {}
    for t in thresholds:
        decide_low = upper < t
        decide_high = lower >= t
        action = decide_low | decide_high
        gt_low = y < t
        correct = (decide_low & gt_low) | (decide_high & (~gt_low))
        out[f"{name}_triage_t{int(t)}_action_rate"] = float(np.mean(action))
        out[f"{name}_triage_t{int(t)}_defer_rate"] = float(1.0 - np.mean(action))
        out[f"{name}_triage_t{int(t)}_actionable_accuracy"] = float(np.mean(correct[action])) if np.any(action) else float("nan")
    return out


def rejection_curve(df: pd.DataFrame, score: np.ndarray, name: str) -> list[dict[str, float]]:
    gt_col = _find_col(df, ["gt_ef", "ef", "EF"])
    pred_col = _find_col(df, ["pred_ef", "EF_pred", "pred_EF"])
    y = _safe_float_array(df[gt_col])
    p = _safe_float_array(df[pred_col])
    rows: list[dict[str, float]] = []
    for reject in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        if reject <= 0:
            keep = np.ones_like(score, dtype=bool)
        else:
            keep = score <= np.quantile(score, 1.0 - reject)
        low = y < 40.0
        mid = (y >= 40.0) & (y < 50.0)
        rows.append({
            "method": name,
            "reject_rate": float(reject),
            "keep_rate": float(np.mean(keep)),
            "n_keep": int(np.sum(keep)),
            "MAE_EF": float(np.mean(np.abs(p[keep] - y[keep]))) if np.any(keep) else float("nan"),
            "HFrEF_miss_rate": float(np.mean(p[keep & low] >= 40.0)) if np.any(keep & low) else float("nan"),
            "borderline_to_normal_rate": float(np.mean(p[keep & mid] >= 50.0)) if np.any(keep & mid) else float("nan"),
        })
    return rows


def prepare_df(path: str | Path, seq_len: int, length_scale: float, gp_noise: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = add_gp_features(df, seq_len=seq_len, length_scale=length_scale, noise=gp_noise)
    df = add_multisource_features(df)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="GP-informed multi-source uncertainty + conformal calibration for Stage2 EF predictions.")
    parser.add_argument("--train_csv", default=None, help="Optional TRAIN predictions CSV for fitting the sigma model. If omitted, calibration CSV is used.")
    parser.add_argument("--calibration_csv", required=True, help="VAL/calibration predictions CSV. Used only for qhat conformal calibration.")
    parser.add_argument("--target_csv", required=True, help="TEST/target predictions CSV to be interval-calibrated.")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--rejection_csv", default=None)
    parser.add_argument("--alpha", type=float, default=0.10, help="1-alpha is target coverage, e.g. alpha=0.1 for 90%% intervals.")
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--gp_length_scale", type=float, default=0.16)
    parser.add_argument("--gp_noise", type=float, default=0.08)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--min_sigma", type=float, default=0.5)
    parser.add_argument("--max_sigma", type=float, default=30.0)
    args = parser.parse_args()

    train_df = prepare_df(args.train_csv, args.seq_len, args.gp_length_scale, args.gp_noise) if args.train_csv else None
    calib_df = prepare_df(args.calibration_csv, args.seq_len, args.gp_length_scale, args.gp_noise)
    target_df = prepare_df(args.target_csv, args.seq_len, args.gp_length_scale, args.gp_noise)

    gt_col = _find_col(calib_df, ["gt_ef", "ef", "EF"])
    pred_col = _find_col(calib_df, ["pred_ef", "EF_pred", "pred_EF"])
    y_cal = _safe_float_array(calib_df[gt_col])
    p_cal = _safe_float_array(calib_df[pred_col])
    y_tar_col = _find_col(target_df, ["gt_ef", "ef", "EF"])
    p_tar_col = _find_col(target_df, ["pred_ef", "EF_pred", "pred_EF"])
    y_tar = _safe_float_array(target_df[y_tar_col])
    p_tar = _safe_float_array(target_df[p_tar_col])

    # U0: homoscedastic conformal baseline.
    q0 = conformal_q(np.abs(y_cal - p_cal), args.alpha)
    target_df["u0_sigma"] = q0
    target_df["u0_lower"] = p_tar - q0
    target_df["u0_upper"] = p_tar + q0

    # U1: raw model sigma-aware conformal, falling back to global sigma if unavailable.
    sigma_col = _find_col(calib_df, ["sigma_ef", "pred_sigma_ef", "uncertainty_difficulty"], required=False)
    if sigma_col is not None:
        s_cal = np.clip(_safe_float_array(calib_df[sigma_col], 1.0), args.min_sigma, args.max_sigma)
        s_tar = np.clip(_safe_float_array(target_df[sigma_col], 1.0), args.min_sigma, args.max_sigma)
    else:
        s_cal = np.full_like(y_cal, max(np.std(y_cal - p_cal), args.min_sigma))
        s_tar = np.full_like(y_tar, max(np.std(y_cal - p_cal), args.min_sigma))
    q1 = conformal_q(np.abs(y_cal - p_cal) / np.clip(s_cal, args.min_sigma, None), args.alpha)
    target_df["u1_sigma_raw"] = s_tar
    target_df["u1_lower"] = p_tar - q1 * s_tar
    target_df["u1_upper"] = p_tar + q1 * s_tar

    # U2: GP + multi-source sigma-aware conformal.
    sigma_fit_df = train_df if train_df is not None else calib_df
    cols = feature_columns(sigma_fit_df)
    # Align feature columns across splits.
    for df in [calib_df, target_df]:
        for c in cols:
            if c not in df.columns:
                df[c] = 0.0
    sigma_model = fit_ridge_sigma(sigma_fit_df, cols, ridge=args.ridge, min_sigma=args.min_sigma, max_sigma=args.max_sigma)
    s2_cal = sigma_model.predict(calib_df[cols].to_numpy(dtype=np.float64))
    s2_tar = sigma_model.predict(target_df[cols].to_numpy(dtype=np.float64))
    q2 = conformal_q(np.abs(y_cal - p_cal) / np.clip(s2_cal, args.min_sigma, None), args.alpha)
    target_df["u2_sigma_gp_multisource"] = s2_tar
    target_df["u2_lower"] = p_tar - q2 * s2_tar
    target_df["u2_upper"] = p_tar + q2 * s2_tar
    target_df["u2_interval_width"] = target_df["u2_upper"] - target_df["u2_lower"]
    target_df["u2_covered"] = ((y_tar >= target_df["u2_lower"].to_numpy()) & (y_tar <= target_df["u2_upper"].to_numpy())).astype(int)

    metrics: dict[str, Any] = {
        "alpha": args.alpha,
        "target_coverage": 1.0 - args.alpha,
        "n_calibration": int(len(calib_df)),
        "n_target": int(len(target_df)),
        "q0": q0,
        "q1": q1,
        "q2": q2,
        "sigma_feature_count": int(len(cols)),
        "sigma_features": cols,
    }
    metrics.update(interval_metrics(target_df, target_df["u0_lower"].to_numpy(), target_df["u0_upper"].to_numpy(), "U0_global"))
    metrics.update(interval_metrics(target_df, target_df["u1_lower"].to_numpy(), target_df["u1_upper"].to_numpy(), "U1_raw_sigma"))
    metrics.update(interval_metrics(target_df, target_df["u2_lower"].to_numpy(), target_df["u2_upper"].to_numpy(), "U2_gp_multisource"))
    metrics.update(triage_metrics(target_df, target_df["u2_lower"].to_numpy(), target_df["u2_upper"].to_numpy(), "U2_gp_multisource"))

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_df.to_csv(out_path, index=False)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    rej_rows = []
    rej_rows += rejection_curve(target_df, target_df["u2_sigma_gp_multisource"].to_numpy(), "U2_gp_multisource")
    rej_rows += rejection_curve(target_df, target_df["u1_sigma_raw"].to_numpy(), "U1_raw_sigma")
    if args.rejection_csv:
        Path(args.rejection_csv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rej_rows).to_csv(args.rejection_csv, index=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
