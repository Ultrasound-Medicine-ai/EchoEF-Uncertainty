from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.mimic_a4c_dataset import MIMICA4CExternalDataset
from src.eval.metrics import compute_metrics
from src.models.multitask_model import EchoHFRiskModel
from src.train.common_stage import apply_partial_freeze, get_project_root, load_cfg, save_json, set_seed
from src.train.train_stage2_measurement import evaluate


def patient_level_split(df: pd.DataFrame, calib_frac: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    patients = df["patient_id"].astype(str).dropna().unique()
    rng.shuffle(patients)
    n_cal = max(1, int(round(len(patients) * calib_frac)))
    cal_patients = set(patients[:n_cal])
    out = df[["case_id", "patient_id", "study_id"]].copy()
    out["external_split"] = out["patient_id"].astype(str).map(lambda x: "CALIB" if x in cal_patients else "TEST")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="External real-video evaluation on MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mimic_root", required=True)
    parser.add_argument("--filelist_csv", default=None)
    parser.add_argument("--video_subdir", default="mp4")
    parser.add_argument("--label_source", default="a4c", choices=["a4c", "bp"])
    parser.add_argument("--eval_num_clips", type=int, default=None)
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--external_calib_frac", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug_limit", type=int, default=24)
    args = parser.parse_args()

    project_root = get_project_root()
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else project_root / args.config
    cfg = load_cfg(cfg_path)
    set_seed(int(cfg.get("experiment", {}).get("seed", args.seed)))

    d = cfg.setdefault("data", {})
    num_frames = int(args.num_frames or d.get("num_frames", 64))
    image_size = int(args.image_size or d.get("image_size", 112))
    eval_num_clips = int(args.eval_num_clips or d.get("eval_num_clips", 1))
    batch_size = int(args.batch_size or d.get("batch_size", 4))
    num_workers = int(args.num_workers if args.num_workers is not None else d.get("num_workers", 4))
    normalization = str(d.get("normalization", "kinetics"))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = MIMICA4CExternalDataset(
        root=args.mimic_root,
        filelist_csv=args.filelist_csv,
        video_subdir=args.video_subdir,
        label_source=args.label_source,
        num_frames=num_frames,
        image_size=image_size,
        eval_num_clips=eval_num_clips,
        normalization=normalization,
        debug=args.debug,
        debug_limit=args.debug_limit,
    )
    if len(ds) == 0:
        raise RuntimeError("No valid MIMIC samples found. Check mimic_root, mp4 directory, and FileList.csv columns.")

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EchoHFRiskModel(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded checkpoint={args.checkpoint}; missing={len(missing)}, unexpected={len(unexpected)}")
    apply_partial_freeze(model.backbone, cfg)

    print(
        f"MIMIC external eval: n={len(ds)}, label_source={args.label_source}, "
        f"num_frames={num_frames}, eval_num_clips={eval_num_clips}, image_size={image_size}"
    )
    metrics, rows = evaluate(model, loader, device)
    pred = pd.DataFrame(rows)

    meta_cols = [
        "case_id", "patient_id", "study_id", "manufacturer", "manufacturer_model",
        "number_of_frames", "frame_rate", "duration_seconds", "file_size_mb",
        "LVEDV_A4C", "LVESV_A4C", "LVEF_A4C", "LVEDV_BP", "LVESV_BP", "LVEF_BP",
    ]
    meta = ds.df[[c for c in meta_cols if c in ds.df.columns]].copy()
    meta["case_id"] = meta["case_id"].astype(str)
    pred["case_id"] = pred["case_id"].astype(str)
    pred = pred.merge(meta, on="case_id", how="left", suffixes=("", "_meta"))

    # Recompute metrics after metadata merge to avoid any accidental column suffix issue.
    metrics = compute_metrics(pred)
    metrics["n"] = int(len(pred))
    metrics["label_source"] = args.label_source
    metrics["eval_num_clips"] = int(eval_num_clips)

    pred_path = out_dir / "predictions_all.csv"
    pred.to_csv(pred_path, index=False, encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(out_dir / "metrics_all.csv", index=False, encoding="utf-8")
    save_json(out_dir / "metrics_all.json", metrics)

    split_df = patient_level_split(pred, calib_frac=args.external_calib_frac, seed=args.seed)
    split_path = out_dir / "mimic_external_patient_split.csv"
    split_df.to_csv(split_path, index=False, encoding="utf-8")
    pred_split = pred.merge(split_df[["case_id", "external_split"]], on="case_id", how="left")
    cal = pred_split[pred_split["external_split"] == "CALIB"].copy()
    test = pred_split[pred_split["external_split"] == "TEST"].copy()
    cal.to_csv(out_dir / "predictions_external_calib20.csv", index=False, encoding="utf-8")
    test.to_csv(out_dir / "predictions_external_test80.csv", index=False, encoding="utf-8")
    pd.DataFrame([compute_metrics(cal) | {"n": int(len(cal))}]).to_csv(out_dir / "metrics_external_calib20.csv", index=False)
    pd.DataFrame([compute_metrics(test) | {"n": int(len(test))}]).to_csv(out_dir / "metrics_external_test80.csv", index=False)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"saved predictions: {pred_path}")
    print(f"saved patient split: {split_path}")
    print(f"calib20 n={len(cal)}, test80 n={len(test)}")


if __name__ == "__main__":
    main()
