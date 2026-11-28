from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def calibrate(predictions: Path, output: Path, alpha: float, eps: float = 1e-6) -> dict:
    df = pd.read_csv(predictions)
    gt = pd.to_numeric(df["gt_ef"], errors="coerce")
    pred = pd.to_numeric(df["pred_ef"], errors="coerce")
    sigma = pd.to_numeric(df["sigma_ef"], errors="coerce").fillna(0).clip(lower=eps)
    valid = gt.notna() & pred.notna() & sigma.notna()
    r = ((gt[valid] - pred[valid]).abs() / sigma[valid]).to_numpy()
    q = float(np.quantile(r, 1.0 - alpha)) if len(r) else float("nan")
    result = {"alpha": alpha, "q_ef": q, "num_calibration": int(len(r)), "coverage_target": 1.0 - alpha, "sigma_field": "sigma_ef"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def apply_calibration(predictions: Path, calibration: Path, output: Path | None = None) -> Path:
    df = pd.read_csv(predictions)
    cal = json.loads(calibration.read_text(encoding="utf-8"))
    q = float(cal["q_ef"])
    sigma = pd.to_numeric(df["sigma_ef"], errors="coerce").fillna(0).clip(lower=1e-6)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce")
    df["ef_interval_low"] = pred - q * sigma
    df["ef_interval_high"] = pred + q * sigma
    df["interval_cross_40"] = (df["ef_interval_low"] <= 40) & (df["ef_interval_high"] >= 40)
    df["interval_cross_50"] = (df["ef_interval_low"] <= 50) & (df["ef_interval_high"] >= 50)
    out = output or predictions
    df.to_csv(out, index=False, encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--output_predictions", default=None)
    args = p.parse_args()
    pred = Path(args.predictions)
    out = Path(args.output)
    result = calibrate(pred, out, args.alpha)
    if args.apply:
        applied = apply_calibration(pred, out, Path(args.output_predictions) if args.output_predictions else pred)
        print(f"calibration saved={out}, applied={applied}, q_ef={result['q_ef']}")
    else:
        print(f"calibration saved={out}, q_ef={result['q_ef']}")


if __name__ == "__main__":
    main()
