from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def load_curve_artifact(curve: Path) -> dict[str, Any]:
    if curve.suffix == ".npz" and curve.exists():
        with np.load(curve, allow_pickle=True) as data:
            summary = {}
            if "summary" in data:
                raw_summary = data["summary"]
                if isinstance(raw_summary, np.ndarray) and raw_summary.size:
                    summary = json.loads(str(raw_summary.reshape(-1)[0]))
            return {
                "case_id": str(data["case_id"]) if "case_id" in data else curve.stem,
                "mu_v": torch.from_numpy(data["mu_v"]),
                "pi_ed": torch.from_numpy(data["pi_ed"]),
                "pi_es": torch.from_numpy(data["pi_es"]),
                "w_ed": torch.from_numpy(data["w_ed"]),
                "w_es": torch.from_numpy(data["w_es"]),
                "sampled_indices": torch.from_numpy(data["sampled_indices"]),
                "summary": summary,
            }
    return torch.load(curve, map_location="cpu")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--curve", default=None)
    p.add_argument("--curves_dir", default=None)
    p.add_argument("--phase_csv", default=None)
    p.add_argument("--predictions", default=None)
    p.add_argument("--case_id", default=None)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    curve = Path(args.curve) if args.curve else (Path(args.curves_dir) / f"{args.case_id}.npz" if args.curves_dir and args.case_id else None)
    if curve is not None and not curve.exists() and curve.suffix == ".npz":
        alt = curve.with_suffix(".pt")
        curve = alt if alt.exists() else curve
    if curve is not None and curve.exists():
        data = load_curve_artifact(curve); s = data.get("summary", {}); x = range(len(data["pi_ed"]))
        plt.figure(figsize=(7, 3)); plt.plot(x, data["pi_ed"].numpy(), label="pi_ed"); plt.plot(x, data["pi_es"].numpy(), label="pi_es")
        for key, color in [("gt_ed_index", "green"), ("gt_es_index", "red"), ("pred_ed_index", "blue"), ("pred_es_index", "orange")]:
            if key in s: plt.axvline(float(s[key]), color=color, linestyle="--", label=key)
        plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(out / f"{s.get('case_id', args.case_id or 'case')}_phase.png", dpi=150); plt.close()
        print(f"generated 1 files in {out}"); return
    if args.predictions and Path(args.predictions).exists():
        pdf = pd.read_csv(args.predictions)
        if args.case_id: pdf = pdf[pdf["case_id"].astype(str) == str(args.case_id)]
        if not pdf.empty:
            r = pdf.iloc[0]; plt.figure(figsize=(6, 3))
            for key, color in [("gt_ed_index", "green"), ("gt_es_index", "red"), ("pred_ed_index", "blue"), ("pred_es_index", "orange")]:
                if key in r and pd.notna(r[key]): plt.axvline(float(r[key]), label=key, color=color)
            plt.legend(); plt.xlabel("sequence index"); plt.tight_layout(); plt.savefig(out / f"{args.case_id or r.get('case_id', 'case')}_phase_indices.png", dpi=150); plt.close()
            print(f"generated 1 files in {out}"); return
    print(f"generated 0 files in {out}")


if __name__ == "__main__":
    main()
