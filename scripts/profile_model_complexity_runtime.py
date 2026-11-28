from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.multitask_model import EchoHFRiskModel
from src.train.common_stage import (
    apply_partial_freeze,
    get_project_root,
    load_cfg,
    make_echonet_loader,
    set_seed,
)
from src.train.train_stage2_measurement import evaluate


def count_params(model: torch.nn.Module):
    total = 0
    trainable = 0
    backbone = 0
    backbone_trainable = 0

    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
        if name.startswith("backbone."):
            backbone += n
            if p.requires_grad:
                backbone_trainable += n

    head = total - backbone
    head_trainable = trainable - backbone_trainable

    return {
        "total_params": int(total),
        "trainable_params_after_freeze": int(trainable),
        "backbone_params": int(backbone),
        "backbone_trainable_params_after_freeze": int(backbone_trainable),
        "stage2_head_params": int(head),
        "stage2_head_trainable_params_after_freeze": int(head_trainable),
        "total_params_m": total / 1e6,
        "trainable_params_m": trainable / 1e6,
        "backbone_params_m": backbone / 1e6,
        "stage2_head_params_m": head / 1e6,
    }


def file_size_mb(path: Path):
    if not path.exists():
        return None
    return path.stat().st_size / (1024 ** 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="TEST", choices=["TRAIN", "VAL", "TEST"])
    parser.add_argument("--eval_num_clips", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    project_root = get_project_root()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = project_root / ckpt_path

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg(cfg_path)
    cfg.setdefault("data", {})
    cfg["data"]["eval_num_clips"] = int(args.eval_num_clips)
    cfg["data"]["batch_size"] = int(args.batch_size)
    cfg["data"]["num_workers"] = int(args.num_workers)
    cfg.setdefault("train", {})
    cfg["train"]["batch_size"] = int(args.batch_size)

    set_seed(int(cfg.get("experiment", {}).get("seed", 3407)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    model = EchoHFRiskModel(cfg).to(device)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[checkpoint] loaded={ckpt_path}")
    print(f"[checkpoint] missing={len(missing)}, unexpected={len(unexpected)}")

    apply_partial_freeze(model.backbone, cfg)
    model.eval()

    param_info = count_params(model)

    loader = make_echonet_loader(cfg, args.split)
    n_videos = len(loader.dataset)
    eval_num_clips = int(cfg["data"].get("eval_num_clips", 1))
    n_clips = n_videos * eval_num_clips

    print(f"[data] split={args.split}, n_videos={n_videos}, eval_num_clips={eval_num_clips}")
    print(f"[data] batch_size={cfg['data'].get('batch_size')}, num_workers={cfg['data'].get('num_workers')}")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    metrics, rows = evaluate(model, loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    n_rows = len(rows)
    videos_per_sec = n_rows / elapsed_sec if elapsed_sec > 0 else None
    sec_per_video = elapsed_sec / n_rows if n_rows > 0 else None
    ms_per_video = sec_per_video * 1000 if sec_per_video is not None else None
    ms_per_clip = elapsed_sec * 1000 / n_clips if n_clips > 0 else None

    runtime_info = {
        "config": str(cfg_path),
        "checkpoint": str(ckpt_path),
        "checkpoint_size_mb": file_size_mb(ckpt_path),
        "split": args.split,
        "n_videos": int(n_videos),
        "n_rows": int(n_rows),
        "eval_num_clips": int(eval_num_clips),
        "n_effective_clips": int(n_clips),
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "elapsed_sec": float(elapsed_sec),
        "elapsed_min": float(elapsed_sec / 60.0),
        "videos_per_sec": None if videos_per_sec is None else float(videos_per_sec),
        "sec_per_video": None if sec_per_video is None else float(sec_per_video),
        "ms_per_video": None if ms_per_video is None else float(ms_per_video),
        "ms_per_clip": None if ms_per_clip is None else float(ms_per_clip),
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_peak_memory_allocated_mb": (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else None
        ),
        "cuda_peak_memory_reserved_mb": (
            torch.cuda.max_memory_reserved() / (1024 ** 2)
            if torch.cuda.is_available()
            else None
        ),
    }

    result = {}
    result.update(param_info)
    result.update(runtime_info)
    result.update({f"metric_{k}": v for k, v in metrics.items()})

    json_path = out_dir / "profile_model_complexity_runtime.json"
    csv_path = out_dir / "profile_model_complexity_runtime.csv"
    metrics_path = out_dir / "profile_eval_metrics.json"

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame([result]).to_csv(csv_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== Complexity and runtime summary ===")
    keep = [
        "total_params_m",
        "trainable_params_m",
        "backbone_params_m",
        "stage2_head_params_m",
        "checkpoint_size_mb",
        "n_videos",
        "eval_num_clips",
        "elapsed_min",
        "videos_per_sec",
        "ms_per_video",
        "ms_per_clip",
        "cuda_peak_memory_allocated_mb",
        "cuda_peak_memory_reserved_mb",
    ]
    for k in keep:
        print(f"{k}: {result.get(k)}")

    print("\nSaved:")
    print(json_path)
    print(csv_path)
    print(metrics_path)


if __name__ == "__main__":
    main()
