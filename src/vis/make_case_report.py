from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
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


def plot_curves(curve_path: Path, output_dir: Path) -> int:
    if not curve_path.exists():
        return 0
    data = load_curve_artifact(curve_path)
    s = data.get("summary", {})
    made = 0
    x = range(len(data["mu_v"]))
    for name, keys, ylabel in [
        ("volume_curve.png", ["mu_v"], "mu_v"),
        ("phase_probability_curve.png", ["pi_ed", "pi_es"], "probability"),
        ("ed_es_weights_curve.png", ["w_ed", "w_es"], "weight"),
    ]:
        plt.figure(figsize=(7, 3))
        for key in keys:
            plt.plot(x, data[key].numpy(), label=key)
        for key, color in [("gt_ed_index", "green"), ("gt_es_index", "red"), ("pred_ed_index", "blue"), ("pred_es_index", "orange")]:
            if key in s:
                plt.axvline(float(s[key]), color=color, linestyle="--", linewidth=1, label=key)
        if name == "volume_curve.png":
            plt.title(f"GT EF {s.get('gt_ef', ''):.2f} / Pred EF {s.get('pred_ef', ''):.2f}")
        plt.xlabel("sequence index"); plt.ylabel(ylabel); plt.legend(fontsize=7); plt.tight_layout()
        plt.savefig(output_dir / name, dpi=150); plt.close(); made += 1
    return made


def save_frames(video_path: str, output_dir: Path, ed: int | None, es: int | None) -> int:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    idxs = [int(round(x)) for x in pd.Series(range(0, total, max(total // 8, 1))).head(8)]
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if frames:
        fig, axes = plt.subplots(2, 4, figsize=(8, 4)); axes = axes.ravel()
        for ax, fr, idx in zip(axes, frames, idxs):
            ax.imshow(fr); ax.set_title(str(idx)); ax.axis("off")
        plt.tight_layout(); plt.savefig(output_dir / "original_frames_grid.png", dpi=150); plt.close()
    picks = [x for x in [ed, es] if x is not None]
    if picks:
        fig, axes = plt.subplots(1, len(picks), figsize=(4 * len(picks), 4))
        if len(picks) == 1: axes = [axes]
        for ax, idx in zip(axes, picks):
            raw_idx = int(round(idx / max(max(picks), 1) * max(total - 1, 1)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, raw_idx); ok, frame = cap.read()
            if ok: ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ax.set_title(f"seq index {idx}"); ax.axis("off")
        plt.tight_layout(); plt.savefig(output_dir / "ed_es_frames.png", dpi=150); plt.close()
    cap.release()
    return 2 if frames and picks else 1 if frames else 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case_id", default="")
    p.add_argument("--predictions", required=True)
    p.add_argument("--data_root", default="")
    p.add_argument("--curves_dir", default="")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    df = pd.read_csv(args.predictions)
    row = df[df["case_id"].astype(str) == str(args.case_id)] if args.case_id else df.head(1)
    if row.empty:
        row = df.head(1)
    r = row.iloc[0].to_dict()
    out = Path(args.output_dir) / f"case_{r['case_id']}"; out.mkdir(parents=True, exist_ok=True)
    made = save_frames(str(r.get("video_path", "")), out, int(r.get("gt_ed_index", 0)), int(r.get("gt_es_index", 0)))
    if args.curves_dir:
        curve_base = Path(args.curves_dir) / f"{r['case_id']}"
        curve_path = curve_base.with_suffix(".npz") if curve_base.with_suffix(".npz").exists() else curve_base.with_suffix(".pt")
        made += plot_curves(curve_path, out)
    ed_err = abs(int(r.get("gt_ed_index", 0)) - int(r.get("pred_ed_index", 0))) if "pred_ed_index" in r else ""
    es_err = abs(int(r.get("gt_es_index", 0)) - int(r.get("pred_es_index", 0))) if "pred_es_index" in r else ""
    md = [
        f"# Case {r['case_id']}", "",
        f"- GT EF: {r.get('gt_ef', '')}", f"- Pred EF: {r.get('pred_ef', '')}",
        f"- GT EDV / Pred EDV: {r.get('gt_edv', '')} / {r.get('pred_edv', '')}",
        f"- GT ESV / Pred ESV: {r.get('gt_esv', '')} / {r.get('pred_esv', '')}",
        f"- Pred SV: {r.get('pred_sv', '')}",
        f"- raw_ed_frame: {r.get('raw_ed_frame', '')}", f"- raw_es_frame: {r.get('raw_es_frame', '')}",
        f"- gt_ed_index / pred_ed_index: {r.get('gt_ed_index', '')} / {r.get('pred_ed_index', '')}",
        f"- gt_es_index / pred_es_index: {r.get('gt_es_index', '')} / {r.get('pred_es_index', '')}",
        f"- ED index error: {ed_err}", f"- ES index error: {es_err}",
        f"- EF interval: {r.get('ef_interval_low', '')} - {r.get('ef_interval_high', '')}",
        f"- sigma_ef: {r.get('sigma_ef', '')}",
        f"- interval_cross_40: {r.get('interval_cross_40', '')}", f"- interval_cross_50: {r.get('interval_cross_50', '')}",
        f"- uncertainty explanation: {'HFrEF threshold uncertain' if bool(r.get('interval_cross_40', False)) else ''} {'HFmrEF/preserved threshold uncertain' if bool(r.get('interval_cross_50', False)) else ''}",
        f"- EF bucket prediction: {r.get('pred_bucket', '')}", f"- Risk decision: {r.get('risk_decision', '')}",
        f"- Quality score: {r.get('quality_score', '')}", f"- GP difficulty: {r.get('gp_difficulty', '')}",
        f"- Phase entropy: {r.get('phase_entropy', '')}", f"- Failure type: {r.get('failure_type', '')}",
    ]
    (out / "case_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"generated {made + 1} files in {out}")


if __name__ == "__main__":
    main()
