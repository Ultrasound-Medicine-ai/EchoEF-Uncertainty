from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.camus_dataset import CAMUSDataset
from src.models.multitask_model import EchoHFRiskModel

# 兼容不同版本的工程结构
try:
    from src.train.common_stage import (
        apply_partial_freeze,
        get_project_root,
        load_cfg,
        save_json,
        set_seed,
    )
except Exception:
    from src.common_stage import (
        apply_partial_freeze,
        get_project_root,
        load_cfg,
        save_json,
        set_seed,
    )


def make_pseudo_video(image_ed: torch.Tensor, image_es: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Build pseudo cardiac cycle ED -> ES -> ED.

    image_ed: [B, 1, H, W]
    image_es: [B, 1, H, W]
    return:   [B, 3, T, H, W]
    """
    device = image_ed.device
    t = torch.linspace(0.0, 1.0, num_frames, device=device)

    # alpha: 0 at ED, 1 at ES, 0 at ED again
    alpha = torch.where(t <= 0.5, 2.0 * t, 2.0 * (1.0 - t))
    alpha = alpha.view(1, num_frames, 1, 1, 1)

    ed = image_ed.unsqueeze(1)  # [B, 1, 1, H, W]
    es = image_es.unsqueeze(1)

    frames = (1.0 - alpha) * ed + alpha * es  # [B, T, 1, H, W]
    video = frames.permute(0, 2, 1, 3, 4).contiguous()  # [B, 1, T, H, W]
    video = video.repeat(1, 3, 1, 1, 1)  # [B, 3, T, H, W]
    return video


def get_out(out: dict[str, Any], names: list[str], default=None):
    for name in names:
        if name in out:
            return out[name]
    if default is not None:
        return default
    raise KeyError(f"Cannot find any of keys {names} in model output keys={list(out.keys())}")


def bucket_from_ef(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.int64)
    out[(x >= 40.0) & (x < 50.0)] = 1
    out[x >= 50.0] = 2
    return out


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--camus_root", required=True)
    parser.add_argument("--views", default="4CH", help="Comma-separated views, e.g. 4CH or 2CH,4CH")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=112)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path

    cfg = load_cfg(cfg_path)

    # 保证和 Stage2 模型输入一致
    cfg.setdefault("data", {})["num_frames"] = int(args.num_frames)
    cfg.setdefault("data", {})["seq_len"] = int(args.num_frames)
    cfg.setdefault("data", {})["max_seq_len"] = int(args.num_frames)
    cfg.setdefault("data", {})["image_size"] = int(args.image_size)

    set_seed(int(cfg.get("experiment", {}).get("seed", 3407)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model = EchoHFRiskModel(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded checkpoint={args.checkpoint}; missing={len(missing)}, unexpected={len(unexpected)}")

    try:
        apply_partial_freeze(model.backbone, cfg)
    except Exception as e:
        print("[WARN] apply_partial_freeze skipped:", repr(e))

    model.eval()

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    ds = CAMUSDataset(
        camus_root=args.camus_root,
        image_size=args.image_size,
        views=views,
        debug=args.debug,
        debug_patients=8,
    )

    print(f"CAMUS samples={len(ds)}, views={views}, root={args.camus_root}")

    if len(ds) == 0:
        raise RuntimeError(
            f"No CAMUS samples found under {args.camus_root}. "
            f"Please pass --camus_root to the database_nifti directory."
        )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    rows = []

    for batch in loader:
        image_ed = batch["image_ed"].to(device, non_blocking=True)
        image_es = batch["image_es"].to(device, non_blocking=True)
        gt_ef = batch["ef"].to(device, non_blocking=True)

        video = make_pseudo_video(image_ed, image_es, args.num_frames)

        try:
            out = model(video, phase_seq=None)
        except TypeError:
            out = model(video)

        pred_ef_t = get_out(out, ["pred_ef", "ef", "EF"])
        pred_edv_t = get_out(out, ["pred_edv", "edv", "EDV"], default=torch.full_like(pred_ef_t, float("nan")))
        pred_esv_t = get_out(out, ["pred_esv", "esv", "ESV"], default=torch.full_like(pred_ef_t, float("nan")))
        sigma_t = get_out(out, ["sigma_ef", "ef_sigma"], default=torch.zeros_like(pred_ef_t))
        phase_conf_t = get_out(out, ["phase_confidence"], default=torch.zeros_like(pred_ef_t))

        pred_ef = pred_ef_t.detach().cpu().numpy()
        pred_edv = pred_edv_t.detach().cpu().numpy()
        pred_esv = pred_esv_t.detach().cpu().numpy()
        sigma_ef = sigma_t.detach().cpu().numpy()
        phase_conf = phase_conf_t.detach().cpu().numpy()
        gt_ef_np = gt_ef.detach().cpu().numpy()

        patient_ids = batch["patient_id"]
        batch_views = batch["view"]
        qualities = batch["image_quality"]

        for i in range(len(pred_ef)):
            if not np.isfinite(gt_ef_np[i]):
                continue

            rows.append(
                {
                    "patient_id": patient_ids[i],
                    "view": batch_views[i],
                    "image_quality": qualities[i],
                    "gt_ef": float(gt_ef_np[i]),
                    "pred_ef": float(pred_ef[i]),
                    "abs_err_ef": float(abs(pred_ef[i] - gt_ef_np[i])),
                    "pred_edv": float(pred_edv[i]),
                    "pred_esv": float(pred_esv[i]),
                    "sigma_ef": float(sigma_ef[i]),
                    "phase_confidence": float(phase_conf[i]),
                }
            )

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("No valid CAMUS rows with finite EF were found. Check Info_4CH.cfg EF fields.")

    y = df["gt_ef"].to_numpy(dtype=float)
    p = df["pred_ef"].to_numpy(dtype=float)

    gt_bucket = bucket_from_ef(y)
    pred_bucket = bucket_from_ef(p)

    low = y < 40.0
    mid = (y >= 40.0) & (y < 50.0)
    preserved = y >= 50.0

    metrics = {
        "n": int(len(df)),
        "views": views,
        "MAE_EF": float(np.mean(np.abs(p - y))),
        "EF_bucket_accuracy": float(np.mean(gt_bucket == pred_bucket)),
        "EF_lt_40_MAE": float(np.mean(np.abs(p[low] - y[low]))) if low.any() else None,
        "EF_40_50_MAE": float(np.mean(np.abs(p[mid] - y[mid]))) if mid.any() else None,
        "EF_ge_50_MAE": float(np.mean(np.abs(p[preserved] - y[preserved]))) if preserved.any() else None,
        "HFrEF_miss_rate": float(np.mean(p[low] >= 40.0)) if low.any() else None,
        "borderline_to_normal_rate": float(np.mean(p[mid] >= 50.0)) if mid.any() else None,
        "pred_ef_mean": float(np.mean(p)),
        "gt_ef_mean": float(np.mean(y)),
        "pred_ef_std": float(np.std(p)),
        "gt_ef_std": float(np.std(y)),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_dir / "camus_predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(out_dir / "camus_metrics.csv", index=False)
    save_json(out_dir / "camus_metrics.json", metrics)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
