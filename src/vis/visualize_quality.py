from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    df = pd.read_csv(args.predictions)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    made = 0
    if "quality_score" in df.columns:
        plt.figure(figsize=(5, 3)); plt.hist(df["quality_score"].dropna(), bins=20); plt.xlabel("quality_score"); plt.tight_layout(); plt.savefig(out / "quality_score_hist.png", dpi=150); plt.close(); made += 1
    if "quality_level" in df.columns:
        plt.figure(figsize=(4, 3)); df["quality_level"].value_counts().sort_index().plot(kind="bar"); plt.xlabel("quality_level"); plt.tight_layout(); plt.savefig(out / "quality_level_counts.png", dpi=150); plt.close(); made += 1
    print(f"generated {made} files in {out}")


if __name__ == "__main__":
    main()
