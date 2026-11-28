from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.echonet_dataset_stage import EchoNetStageDataset, build_ef_balanced_sampler
from src.data.ef_repeat_sampler import build_lowef_temporal_repeat_sampler


def load_cfg(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def make_echonet_loader(cfg: dict, split: str) -> DataLoader:
    d = cfg["data"]
    debug_limit = None
    if d.get("debug", False):
        debug_limit = d.get("debug_train_samples") if split.upper() == "TRAIN" else d.get("debug_val_samples")
    ds = EchoNetStageDataset(
        d["filelist_csv"],
        d["video_dir"],
        split=split,
        num_frames=d["num_frames"],
        image_size=d["image_size"],
        debug=d.get("debug", False),
        debug_limit=debug_limit,
        skip_invalid_volume=d.get("skip_invalid_volume", True),
        swap_if_reversed=d.get("swap_if_reversed", False),
        volume_tracings_csv=d.get("volume_tracings_csv"),
        sampling_mode=d.get("sampling_mode", "uniform"),
        force_include_ed_es=d.get("force_include_ed_es", True),
        normalization=d.get("normalization", "kinetics"),
    )
    sampler = None
    shuffle = split.upper() == "TRAIN"

    # TRAIN-only temporal repeat sampling. This repeats low/mid EF dataset indices
    # inside each training epoch. It must never be used for VAL/TEST metrics.
    lowef_aug = d.get("lowef_temporal_augmentation", {}) or {}
    if split.upper() == "TRAIN" and bool(lowef_aug.get("enabled", False)):
        sampler = build_lowef_temporal_repeat_sampler(ds, lowef_aug)
        shuffle = False
    elif split.upper() == "TRAIN" and d.get("balanced_ef_sampler", False):
        sampler = build_ef_balanced_sampler(ds)
        shuffle = False
    return DataLoader(
        ds,
        batch_size=d.get("batch_size", 4),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=d.get("num_workers", 4),
        pin_memory=torch.cuda.is_available(),
        drop_last=split.upper() == "TRAIN",
    )


def clinical_score(metrics: dict[str, float], weights: dict[str, float] | None = None) -> float:
    w = weights or {}
    score = 0.0
    score += w.get("mae_ef", 1.0) * safe_float(metrics.get("MAE_EF", float("nan")))
    score += w.get("hfrEF_miss_rate", 10.0) * safe_float(metrics.get("HFrEF_miss_rate", 0.0))
    score += w.get("borderline_to_normal_rate", 5.0) * safe_float(metrics.get("borderline_to_normal_rate", 0.0))
    score += w.get("low_mae", 0.5) * safe_float(metrics.get("EF_lt_40_MAE", 0.0))
    score += w.get("mid_mae", 0.3) * safe_float(metrics.get("EF_40_50_MAE", 0.0))
    return float(score)


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        y = float(x)
        if math.isnan(y) or math.isinf(y):
            return default
        return y
    except Exception:
        return default


def compute_ef_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    gt = pd.to_numeric(df["gt_ef"], errors="coerce")
    pred = pd.to_numeric(df["pred_ef"], errors="coerce")
    out: dict[str, float] = {}
    out["MAE_EF"] = float((gt - pred).abs().mean())
    masks = {
        "EF_lt_40_MAE": gt < 40,
        "EF_40_50_MAE": (gt >= 40) & (gt < 50),
        "EF_ge_50_MAE": gt >= 50,
    }
    for key, mask in masks.items():
        out[key] = float((gt[mask] - pred[mask]).abs().mean()) if mask.any() else float("nan")
    out["HFrEF_miss_rate"] = float(((gt < 40) & (pred >= 40)).sum() / max((gt < 40).sum(), 1))
    out["borderline_to_normal_rate"] = float((((gt >= 40) & (gt < 50)) & (pred >= 50)).sum() / max(((gt >= 40) & (gt < 50)).sum(), 1))
    gt_bucket = np.where(gt.to_numpy() < 40, 0, np.where(gt.to_numpy() < 50, 1, 2))
    pred_bucket = np.where(pred.to_numpy() < 40, 0, np.where(pred.to_numpy() < 50, 1, 2))
    out["EF_bucket_accuracy"] = float((gt_bucket == pred_bucket).mean())
    out["clinical_score"] = clinical_score(out)
    return out


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_project_root() -> Path:
    root = Path(os.environ.get("ECHOHF_PROJECT_ROOT", Path.cwd()))
    if not (root / "configs").exists():
        root = Path(__file__).resolve().parents[2]
    return root


def make_param_groups(model: torch.nn.Module, cfg: dict) -> list[dict[str, Any]]:
    lr_backbone = float(cfg["train"].get("lr_backbone", cfg["train"].get("learning_rate", 1e-4)))
    lr_head = float(cfg["train"].get("lr_head", cfg["train"].get("learning_rate", 1e-4)))
    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone"):
            backbone_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})
    if head_params:
        groups.append({"params": head_params, "lr": lr_head})
    return groups


def apply_partial_freeze(backbone: torch.nn.Module, cfg: dict) -> None:
    for attr, key in [("stem", "freeze_stem"), ("layer1", "freeze_layer1"), ("layer2", "freeze_layer2"), ("layer3", "freeze_layer3")]:
        if cfg.get("model", {}).get(key, False) and hasattr(backbone, attr):
            for p in getattr(backbone, attr).parameters():
                p.requires_grad = False


def load_backbone_from_checkpoint(model: torch.nn.Module, ckpt_path: str | Path, strict: bool = False) -> None:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"pretrained_backbone_path not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    model_state = model.state_dict()
    filtered = {}
    for k, v in state.items():
        # Stage1 model saves keys like backbone.stem.0.weight; Stage2 model has the same prefix.
        if k.startswith("module."):
            k2 = k[len("module."):]
        else:
            k2 = k
        if k2.startswith("backbone.") and k2 in model_state and model_state[k2].shape == v.shape:
            filtered[k2] = v
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"Loaded backbone tensors from {ckpt_path}: {len(filtered)} tensors")
    if strict and not filtered:
        raise RuntimeError(f"No backbone tensors loaded from {ckpt_path}")
    if len(filtered) == 0:
        raise RuntimeError(f"No matched backbone tensors in {ckpt_path}; check checkpoint format")
