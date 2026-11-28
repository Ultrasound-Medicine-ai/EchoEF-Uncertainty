from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_bland_altman(df, out):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce")
    pred = pd.to_numeric(df["pred_ef"], errors="coerce")
    mean = (gt + pred) / 2
    diff = pred - gt
    bias = diff.mean(); sd = diff.std()
    plt.figure(figsize=(5,4))
    plt.scatter(mean, diff, s=8, alpha=0.5)
    plt.axhline(bias, linestyle="-")
    plt.axhline(bias + 1.96*sd, linestyle="--")
    plt.axhline(bias - 1.96*sd, linestyle="--")
    plt.xlabel("Mean EF (%)")
    plt.ylabel("Predicted - ground truth EF (%)")
    plt.title("Bland-Altman for EF")
    plt.tight_layout(); plt.savefig(out, dpi=220); plt.close()


def save_bucket_error(df, out):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce")
    err = pd.to_numeric(df["abs_err_ef"], errors="coerce") if "abs_err_ef" in df.columns else (gt - pd.to_numeric(df["pred_ef"], errors="coerce")).abs()
    bins = [gt < 40, (gt >= 40) & (gt < 50), gt >= 50]
    labels = ["EF < 40", "40 ≤ EF < 50", "EF ≥ 50"]
    vals = [float(err[m].mean()) for m in bins]
    plt.figure(figsize=(5,4))
    plt.bar(labels, vals)
    plt.ylabel("EF MAE (%)")
    plt.title("EF error by clinical bucket")
    plt.xticks(rotation=15)
    plt.tight_layout(); plt.savefig(out, dpi=220); plt.close()


def save_interval_width(df, prefix, out):
    lo = f"{prefix}_low" if f"{prefix}_low" in df.columns else "ef_interval_low"
    hi = f"{prefix}_high" if f"{prefix}_high" in df.columns else "ef_interval_high"
    if lo not in df.columns or hi not in df.columns:
        return
    width = pd.to_numeric(df[hi], errors="coerce") - pd.to_numeric(df[lo], errors="coerce")
    sigma = pd.to_numeric(df.get("sigma_ef", pd.Series(np.nan, index=df.index)), errors="coerce")
    plt.figure(figsize=(5,4))
    plt.scatter(sigma, width, s=8, alpha=0.5)
    plt.xlabel("Predicted uncertainty σ")
    plt.ylabel("EF interval width (%)")
    plt.title("Interval width versus uncertainty")
    plt.tight_layout(); plt.savefig(out, dpi=220); plt.close()


def save_threshold_triage(df, prefix, out):
    lo = f"{prefix}_low" if f"{prefix}_low" in df.columns else "ef_interval_low"
    hi = f"{prefix}_high" if f"{prefix}_high" in df.columns else "ef_interval_high"
    if lo not in df.columns or hi not in df.columns:
        return
    vals=[]
    for t in [40, 50]:
        defer = ((df[lo] <= t) & (t <= df[hi])).mean()
        vals.append(float(defer))
    plt.figure(figsize=(4,4))
    plt.bar(["40% cutoff", "50% cutoff"], vals)
    plt.ylabel("Defer / review rate")
    plt.ylim(0, 1)
    plt.title("Threshold-aware interval triage")
    plt.tight_layout(); plt.savefig(out, dpi=220); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_csv", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--interval_prefix", default="ef_interval_cp")
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.predictions_csv)
    save_bland_altman(df, out / "fig_bland_altman.png")
    save_bucket_error(df, out / "fig_error_by_bucket.png")
    save_interval_width(df, args.interval_prefix, out / "fig_interval_width_vs_uncertainty.png")
    save_threshold_triage(df, args.interval_prefix, out / "fig_threshold_triage.png")
    print(f"saved figures to {out}")


if __name__ == "__main__":
    main()
