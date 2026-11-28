from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def point_metrics(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    gt_edv = pd.to_numeric(df["gt_edv"], errors="coerce")
    gt_esv = pd.to_numeric(df["gt_esv"], errors="coerce")
    gt_ef = pd.to_numeric(df["gt_ef"], errors="coerce")
    pr_edv = pd.to_numeric(df["pred_edv"], errors="coerce")
    pr_esv = pd.to_numeric(df["pred_esv"], errors="coerce")
    pr_ef = pd.to_numeric(df["pred_ef"], errors="coerce")
    out = {
        "n": int(len(df)),
        "MAE_EDV": float((gt_edv - pr_edv).abs().mean()),
        "MAE_ESV": float((gt_esv - pr_esv).abs().mean()),
        "MAE_EF": float((gt_ef - pr_ef).abs().mean()),
        "EF_bucket_accuracy": float((np.where(gt_ef < 40, 0, np.where(gt_ef < 50, 1, 2)) == np.where(pr_ef < 40, 0, np.where(pr_ef < 50, 1, 2))).mean()),
        "HFrEF_miss_rate": float(((gt_ef < 40) & (pr_ef >= 40)).sum() / max((gt_ef < 40).sum(), 1)),
    }
    return out


def uq_metrics(metrics: dict, prefix: str = "U2_gp_multisource") -> dict:
    def g(k, default=np.nan):
        return metrics.get(f"{prefix}_{k}", default)
    return {
        "U2_coverage": g("coverage"),
        "U2_mean_width": g("mean_width"),
        "T40_actionable_accuracy": g("triage_t40_actionable_accuracy"),
        "T40_defer_rate": g("triage_t40_defer_rate"),
        "T50_actionable_accuracy": g("triage_t50_actionable_accuracy"),
        "T50_defer_rate": g("triage_t50_defer_rate"),
    }


def rejection20(rej_csv: Path) -> float:
    if not rej_csv.exists():
        return np.nan
    df = pd.read_csv(rej_csv)
    sub = df[(df["method"] == "U2_gp_multisource") & (np.isclose(df["reject_rate"], 0.20))]
    if len(sub) == 0:
        return np.nan
    return float(sub.iloc[0]["MAE_EF"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="stage2_tim_v2_one_shot_tracing_fixed")
    parser.add_argument("--mimic_dir", required=True)
    parser.add_argument("--echonet_uq_json", default=None)
    parser.add_argument("--echonet_predictions_csv", default=None)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    mimic_dir = Path(args.mimic_dir)
    out_dir = Path(args.output_dir) if args.output_dir else mimic_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    if args.echonet_predictions_csv:
        p = point_metrics(Path(args.echonet_predictions_csv))
        uq = uq_metrics(load_json(Path(args.echonet_uq_json))) if args.echonet_uq_json else {}
        row = {"Setting": "EchoNet-Dynamic TEST"} | p | uq
        rows.append(row)

    zero_pred = mimic_dir / "predictions_all.csv"
    zero_json = mimic_dir / "uq_mimic_zeroshot_alpha005_metrics.json"
    zero_rej = mimic_dir / "uq_mimic_zeroshot_alpha005_rejection.csv"
    if zero_pred.exists():
        row = {"Setting": "MIMIC external zero-shot"} | point_metrics(zero_pred) | uq_metrics(load_json(zero_json))
        row["Reject20_EF_MAE"] = rejection20(zero_rej)
        rows.append(row)

    recal_pred = mimic_dir / "predictions_external_test80.csv"
    recal_json = mimic_dir / "uq_mimic_recal_alpha005_metrics.json"
    recal_rej = mimic_dir / "uq_mimic_recal_alpha005_rejection.csv"
    if recal_pred.exists():
        row = {"Setting": "MIMIC external recalibrated"} | point_metrics(recal_pred) | uq_metrics(load_json(recal_json))
        row["Reject20_EF_MAE"] = rejection20(recal_rej)
        rows.append(row)

    df = pd.DataFrame(rows)
    raw_path = out_dir / "table_mimic_external_validation_alpha005.csv"
    df.to_csv(raw_path, index=False)

    paper = df.copy()
    percent_cols = [
        "EF_bucket_accuracy", "HFrEF_miss_rate", "U2_coverage",
        "T40_actionable_accuracy", "T40_defer_rate", "T50_actionable_accuracy", "T50_defer_rate",
    ]
    for c in percent_cols:
        if c in paper.columns:
            paper[c] = paper[c] * 100.0
    for c in paper.columns:
        if c != "Setting":
            paper[c] = pd.to_numeric(paper[c], errors="coerce").round(2)
    paper_path = out_dir / "table_mimic_external_validation_alpha005_paper.csv"
    paper.to_csv(paper_path, index=False)

    print("===== MIMIC external validation paper table =====")
    print(paper.to_string(index=False))
    print("saved:", raw_path)
    print("saved:", paper_path)


if __name__ == "__main__":
    main()
