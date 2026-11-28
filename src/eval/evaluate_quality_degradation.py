from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    df = pd.read_csv(args.predictions)
    if {"quality_score", "gt_quality_score"}.issubset(df.columns):
        df["abs_quality_error"] = (df["quality_score"] - df["gt_quality_score"]).abs()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"quality degradation eval rows={len(df)}, output={args.output}")


if __name__ == "__main__":
    main()
