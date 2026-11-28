from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _safe_corr(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna()
    if valid.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_csv", required=True)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--interval_prefix", default="ef_interval_cp")
    ap.add_argument("--quality_col", default="quality_score")
    ap.add_argument("--quality_low_is_bad", action="store_true")
    ap.add_argument("--width_threshold", type=float, default=None)
    ap.add_argument("--branch_disagreement_threshold", type=float, default=None)
    ap.add_argument("--quality_threshold", type=float, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.predictions_csv)
    lo = f"{args.interval_prefix}_low"
    hi = f"{args.interval_prefix}_high"
    if lo not in df.columns or hi not in df.columns:
        raise ValueError(f"Missing interval columns {lo}/{hi}")

    df["interval_width"] = pd.to_numeric(df[hi], errors="coerce") - pd.to_numeric(df[lo], errors="coerce")
    df["defer_40"] = (df[lo] <= 40) & (40 <= df[hi])
    df["defer_50"] = (df[lo] <= 50) & (50 <= df[hi])

    if args.width_threshold is None:
        args.width_threshold = float(df["interval_width"].quantile(0.75))
    df["defer_width"] = df["interval_width"] > float(args.width_threshold)

    if "branch_disagreement" in df.columns:
        bd = pd.to_numeric(df["branch_disagreement"], errors="coerce")
        if args.branch_disagreement_threshold is None:
            args.branch_disagreement_threshold = float(bd.quantile(0.75))
        df["defer_branch"] = bd > float(args.branch_disagreement_threshold)
    else:
        df["defer_branch"] = False

    if args.quality_col in df.columns:
        q = pd.to_numeric(df[args.quality_col], errors="coerce")
        if args.quality_threshold is not None:
            if args.quality_low_is_bad:
                df["defer_quality"] = q < float(args.quality_threshold)
            else:
                df["defer_quality"] = q > float(args.quality_threshold)
        else:
            df["defer_quality"] = False
    else:
        q = pd.Series([np.nan] * len(df))
        df["defer_quality"] = False

    df["defer_any"] = df["defer_40"] | df["defer_50"] | df["defer_width"] | df["defer_branch"] | df["defer_quality"]

    metrics = {
        "n": int(len(df)),
        "mean_width": float(df["interval_width"].mean()),
        "median_width": float(df["interval_width"].median()),
        "width_threshold": float(args.width_threshold),
        "branch_disagreement_threshold": None if args.branch_disagreement_threshold is None else float(args.branch_disagreement_threshold),
        "defer_40_rate": float(df["defer_40"].mean()),
        "defer_50_rate": float(df["defer_50"].mean()),
        "defer_width_rate": float(df["defer_width"].mean()),
        "defer_branch_rate": float(df["defer_branch"].mean()),
        "defer_quality_rate": float(df["defer_quality"].mean()),
        "defer_any_rate": float(df["defer_any"].mean()),
    }

    for col in ["branch_disagreement", "phase_attention_entropy", "ed_weight_entropy", "es_weight_entropy", "volume_curve_smoothness", "clip_ef_std"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            metrics[f"{col}_mean"] = float(s.mean())
            metrics[f"{col}_width_corr"] = _safe_corr(s, df["interval_width"])

    if args.quality_col in df.columns:
        valid = q.notna() & df["interval_width"].notna()
        if valid.any():
            metrics["quality_width_corr_pearson"] = _safe_corr(q, df["interval_width"])
            try:
                metrics["quality_width_corr_spearman"] = float(q[valid].corr(df.loc[valid, "interval_width"], method="spearman"))
            except Exception:
                metrics["quality_width_corr_spearman"] = float("nan")
            bins = pd.qcut(q[valid], q=min(4, int(valid.sum())), duplicates="drop")
            grouped = df.loc[valid].groupby(bins, observed=True)
            metrics["by_quality_bin"] = {
                str(k): {
                    "n": int(len(g)),
                    "mean_quality": float(pd.to_numeric(g[args.quality_col], errors="coerce").mean()),
                    "mean_width": float(g["interval_width"].mean()),
                    "median_width": float(g["interval_width"].median()),
                    "defer_40_rate": float(g["defer_40"].mean()),
                    "defer_50_rate": float(g["defer_50"].mean()),
                    "defer_any_rate": float(g["defer_any"].mean()),
                    "mean_branch_disagreement": float(pd.to_numeric(g.get("branch_disagreement", pd.Series([np.nan] * len(g))), errors="coerce").mean()),
                    "mean_phase_attention_entropy": float(pd.to_numeric(g.get("phase_attention_entropy", pd.Series([np.nan] * len(g))), errors="coerce").mean()),
                }
                for k, g in grouped
            }

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
