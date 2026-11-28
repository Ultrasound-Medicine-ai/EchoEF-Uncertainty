from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    df = pd.read_csv(args.predictions)
    if args.debug:
        df = df.head(5)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    made = 0
    if {"gt_ef", "pred_ef"}.issubset(df.columns):
        plt.figure(figsize=(5, 5)); plt.scatter(df["gt_ef"], df["pred_ef"], s=12); plt.axline((0, 0), slope=1, color="gray"); plt.xlabel("GT EF"); plt.ylabel("Pred EF"); plt.tight_layout(); plt.savefig(out / "ef_scatter.png", dpi=150); plt.close(); made += 1
        err = (df["gt_ef"] - df["pred_ef"]).abs(); plt.figure(figsize=(5, 3)); plt.hist(err.dropna(), bins=20); plt.xlabel("Abs EF error"); plt.tight_layout(); plt.savefig(out / "ef_error_hist.png", dpi=150); plt.close(); made += 1
    if {"gt_bucket", "abs_err_ef"}.issubset(df.columns):
        bucket = df.groupby("gt_bucket")["abs_err_ef"].mean(); plt.figure(figsize=(4, 3)); bucket.plot(kind="bar"); plt.ylabel("EF MAE"); plt.tight_layout(); plt.savefig(out / "ef_error_by_bucket.png", dpi=150); plt.close(); made += 1
    maes = {}
    for name in ["edv", "esv", "ef"]:
        if f"abs_err_{name}" in df.columns:
            maes[name.upper()] = df[f"abs_err_{name}"].mean()
    if maes:
        plt.figure(figsize=(4, 3)); plt.bar(maes.keys(), maes.values()); plt.ylabel("MAE"); plt.tight_layout(); plt.savefig(out / "mae_summary.png", dpi=150); plt.close(); made += 1
    print(f"generated {made} files in {out}")


if __name__ == "__main__":
    main()
