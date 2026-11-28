from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.echonet_tracings import load_echonet_tracing_index

KINETICS_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
KINETICS_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)


def read_frame(video_path: str | Path, frame_idx: int, image_size: int = 224) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        frame = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    else:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return frame


def scale_contour(contour, video_path, image_size: int):
    pts = np.asarray(contour, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return None
    cap = cv2.VideoCapture(str(video_path))
    w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or image_size)
    h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or image_size)
    cap.release()
    pts = pts.copy()
    pts[:, 0] *= image_size / max(w, 1.0)
    pts[:, 1] *= image_size / max(h, 1.0)
    return pts


def parse_json_array(x):
    try:
        if pd.isna(x) or str(x).strip() == "":
            return np.array([])
        return np.asarray(json.loads(x), dtype=float)
    except Exception:
        return np.array([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_csv", required=True)
    ap.add_argument("--volume_tracings_csv", required=True)
    ap.add_argument("--case_id", default=None)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--image_size", type=int, default=224)
    args = ap.parse_args()

    df = pd.read_csv(args.predictions_csv)
    if args.case_id:
        row = df[df["case_id"].astype(str) == args.case_id].iloc[0]
    else:
        # Default: a difficult case with moderate error and available tracing.
        cand = df[df.get("has_tracing", True).astype(bool)].copy()
        if "abs_err_ef" in cand.columns:
            cand = cand.sort_values("abs_err_ef", ascending=False)
        row = cand.iloc[0]
    case_id = str(row["case_id"])
    tracing_index = load_echonet_tracing_index(args.volume_tracings_csv)
    tr = tracing_index.get(case_id, {})
    video_path = row["video_path"]
    ed_frame = int(row["raw_ed_frame"])
    es_frame = int(row["raw_es_frame"])
    ed_img = read_frame(video_path, ed_frame, args.image_size)
    es_img = read_frame(video_path, es_frame, args.image_size)
    ed_cont = scale_contour(tr.get("raw_ed_contour", []), video_path, args.image_size)
    es_cont = scale_contour(tr.get("raw_es_contour", []), video_path, args.image_size)

    curve = parse_json_array(row.get("volume_curve_json", ""))
    ed_w = parse_json_array(row.get("ed_weights_json", ""))
    es_w = parse_json_array(row.get("es_weights_json", ""))
    phase = parse_json_array(row.get("phase_seq_json", ""))
    x = np.arange(len(curve)) if len(curve) else np.arange(max(len(ed_w), len(es_w), 1))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(ed_img)
    if ed_cont is not None:
        axes[0].plot(ed_cont[:, 0], ed_cont[:, 1], linewidth=2)
    axes[0].set_title(f"GT ED frame {ed_frame}")
    axes[0].axis("off")

    axes[1].imshow(es_img)
    if es_cont is not None:
        axes[1].plot(es_cont[:, 0], es_cont[:, 1], linewidth=2)
    axes[1].set_title(f"GT ES frame {es_frame}")
    axes[1].axis("off")

    ax = axes[2]
    if len(curve):
        ax.plot(x, curve, label="Volume-evidence curve")
    if len(ed_w):
        ax2 = ax.twinx()
        ax2.plot(np.arange(len(ed_w)), ed_w, linestyle="--", label="ED soft weight")
        ax2.plot(np.arange(len(es_w)), es_w, linestyle=":", label="ES soft weight")
        ax2.set_ylabel("Soft weight")
        ax2.legend(loc="lower right", fontsize=8)
    if len(phase):
        ax.scatter(np.arange(len(phase)), np.interp(phase, [0, 1], [np.nanmin(curve) if len(curve) else 0, np.nanmax(curve) if len(curve) else 1]), s=4, alpha=0.3, label="Phase prior")
    ax.set_title(f"EF gt={row.get('gt_ef', np.nan):.1f}, pred={row.get('pred_ef', np.nan):.1f}")
    ax.set_xlabel("Sampled frame index")
    ax.set_ylabel("Evidence value")
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(f"Measurement chain: {case_id}")
    fig.tight_layout()
    out_path = out_dir / f"measurement_chain_{case_id}.png"
    fig.savefig(out_path, dpi=220)
    print(out_path)


if __name__ == "__main__":
    main()
