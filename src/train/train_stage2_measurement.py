from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.echonet_dataset_stage import ef_bucket_tensor
from src.eval.metrics import compute_metrics
from src.eval.risk_stratifier import failure_type, risk_decision
from src.losses.clinical_losses import ClinicalAsymmetricLoss
from src.losses.stage2_losses import stage2_structured_loss
from src.losses.uncertainty_losses import HeteroscedasticGaussianNLL
from src.models.multitask_model import EchoHFRiskModel
from src.train.common_stage import (
    apply_partial_freeze,
    batch_to_device,
    clinical_score,
    get_project_root,
    load_backbone_from_checkpoint,
    load_cfg,
    make_echonet_loader,
    make_param_groups,
    save_json,
    set_seed,
)

PRED_FIELDS = [
    "case_id", "video_path", "split", "raw_gt_edv", "raw_gt_esv", "gt_edv", "gt_esv", "gt_sv", "gt_ef",
    "gt_ef_raw_label", "gt_ef_from_volume", "raw_ed_frame", "raw_es_frame", "raw_ed_area", "raw_es_area", "area_ratio_es_ed", "has_tracing",
    "frame_count", "fps", "ed_es_frame_distance", "cycle_length_proxy_frames", "cycle_length_proxy_sec", "phase_coverage_score",
    "pred_edv", "pred_esv", "pred_sv", "pred_ef", "aux_pred_ef", "pooled_edv", "pooled_esv", "pooled_ef", "curve_edv", "curve_esv", "curve_ef", "hybrid_alpha", "hybrid_gate_edv", "hybrid_gate_esv", "branch_disagreement", "phase_attention_entropy", "phase_beta",
    "abs_err_edv", "abs_err_esv", "abs_err_sv", "abs_err_ef", "gt_bucket", "pred_bucket", "prob_low", "prob_mid", "prob_preserved",
    "gt_ed_index", "gt_es_index", "pred_ed_index", "pred_es_index", "sigma_ef", "clip_ef_std", "clip_edv_std", "clip_esv_std",
    "ef_interval_low", "ef_interval_high", "interval_cross_40", "interval_cross_50", "risk_decision", "failure_type",
    "ed_weight_entropy", "es_weight_entropy", "phase_confidence", "uncertainty_difficulty", "self_curve_disagreement", "localization_gate_edv", "localization_gate_esv", "spatial_entropy", "phase_selection_temperature", "volume_curve_range", "volume_curve_smoothness", "ed_weights_json", "es_weights_json", "volume_curve_json", "phase_seq_json", "sampled_indices_json",
]


def _json_1d(x: torch.Tensor | None, max_len: int = 256) -> str:
    if x is None:
        return ""
    arr = x.detach().float().cpu().flatten().tolist()
    if len(arr) > max_len:
        arr = arr[:max_len]
    return json.dumps([round(float(v), 6) for v in arr])


def get_phase_dropout_prob(epoch: int | None, cfg: dict) -> float:
    pcfg = cfg.get("train", {}).get("phase_curriculum", {})
    if not bool(pcfg.get("enabled", True)) or epoch is None:
        return 0.0
    warmup = int(pcfg.get("gt_warmup_epochs", 50))
    ramp = int(pcfg.get("dropout_ramp_epochs", 100))
    final_p = float(pcfg.get("final_dropout_prob", 1.0))
    if epoch <= warmup:
        return 0.0
    return min(final_p, final_p * float(epoch - warmup) / float(max(1, ramp)))


def get_phase_selection_tau(epoch: int | None, cfg: dict) -> float:
    pcfg = cfg.get("train", {}).get("phase_selection_temperature", {})
    if epoch is None or not bool(pcfg.get("enabled", True)):
        return float(cfg.get("model", {}).get("phase_selection_tau", 0.8))
    start_tau = float(pcfg.get("start", 2.0))
    end_tau = float(pcfg.get("end", 0.8))
    warmup = int(pcfg.get("warmup_epochs", 50))
    ramp = int(pcfg.get("ramp_epochs", 150))
    if epoch <= warmup:
        return start_tau
    alpha = min(1.0, float(epoch - warmup) / float(max(1, ramp)))
    return (1.0 - alpha) * start_tau + alpha * end_tau


def set_model_phase_temperature(model: torch.nn.Module, tau: float) -> None:
    target = model.module if hasattr(model, "module") else model
    if hasattr(target, "set_phase_selection_temperature"):
        target.set_phase_selection_temperature(tau)


def _model_forward(model: torch.nn.Module, batch: dict[str, Any], epoch: int | None = None, cfg: dict | None = None) -> dict[str, torch.Tensor]:
    phase_seq = batch.get("phase_seq")
    if cfg is not None and model.training and phase_seq is not None:
        if random.random() < get_phase_dropout_prob(epoch, cfg):
            phase_seq = None
    return model(batch["video"], phase_seq=phase_seq)

def _training_monitors(
    out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    loss_items: dict[str, float],
) -> dict[str, float]:
    """Cheap log-only diagnostics for the one-shot TIM training run."""
    with torch.no_grad():
        pred_ef = out["pred_ef"].detach()
        gt_ef = batch["gt_ef"].detach()
        monitors: dict[str, float] = {
            "phase_conf": float(out.get("phase_confidence", torch.zeros_like(pred_ef)).detach().mean().cpu()),
            "self_w": float((0.5 * (
                out.get("localization_gate_edv", torch.zeros_like(pred_ef))
                + out.get("localization_gate_esv", torch.zeros_like(pred_ef))
            )).detach().mean().cpu()),
            "ef_bias": float((pred_ef.mean() - gt_ef.mean()).detach().cpu()),
            "ratio": float(loss_items.get("monitor_pred_volume_ratio", 0.0)),
            "sp_ent": float(out.get("spatial_entropy", torch.zeros_like(pred_ef)).detach().mean().cpu()),
            "tau": float(out.get("phase_selection_temperature", torch.zeros_like(pred_ef)).detach().mean().cpu()),
        }
        if "ed_index_seq" in batch and "ed_logits" in out:
            valid = batch.get("has_tracing", torch.ones_like(batch["ed_index_seq"], dtype=torch.bool)).bool()
            if valid.any():
                ed_pred = out["ed_logits"].detach().argmax(dim=1)
                es_pred = out["es_logits"].detach().argmax(dim=1)
                monitors["ed_acc"] = float((ed_pred[valid] == batch["ed_index_seq"][valid]).float().mean().cpu())
                monitors["es_acc"] = float((es_pred[valid] == batch["es_index_seq"][valid]).float().mean().cpu())
        # Track largest individual loss term to catch a runaway objective.
        loss_vals = [abs(float(v)) for k, v in loss_items.items() if k.startswith("loss_")]
        if loss_vals:
            monitors["loss_max"] = max(loss_vals)
    return monitors


def _aggregate_multiclip_outputs(out: dict[str, torch.Tensor], bsz: int, num_clips: int) -> dict[str, torch.Tensor]:
    """Aggregate B*K clip predictions into B study-level predictions.

    EDV and ESV are averaged first; EF is recomputed from mean EDV/ESV to preserve
    the physiological formula. Clip variance is carried as uncertainty features.
    """
    agg: dict[str, torch.Tensor] = {}
    scalars = [
        "pred_edv", "pred_esv", "pred_sv", "pred_ef", "aux_pred_ef", "pooled_edv", "pooled_esv", "pooled_ef",
        "curve_edv", "curve_esv", "curve_ef", "sigma_edv", "sigma_esv", "sigma_ef", "hybrid_alpha",
        "hybrid_gate_edv", "hybrid_gate_esv", "branch_disagreement", "phase_attention_entropy", "phase_beta",
        "ed_weight_entropy", "es_weight_entropy", "phase_confidence", "uncertainty_difficulty",
        "self_curve_disagreement", "localization_gate_edv", "localization_gate_esv", "spatial_entropy",
        "phase_selection_temperature", "self_edv", "self_esv", "self_ef", "evidence_edv", "evidence_esv", "evidence_ef",
    ]
    for key in scalars:
        if key in out and out[key].ndim == 1 and out[key].shape[0] == bsz * num_clips:
            vals = out[key].reshape(bsz, num_clips)
            agg[key] = vals.mean(dim=1)
            agg[f"clip_{key}_std"] = vals.std(dim=1, unbiased=False)

    # Recompute final study-level SV/EF from aggregated EDV/ESV.
    if "pred_edv" in agg and "pred_esv" in agg:
        agg["pred_sv"] = (agg["pred_edv"] - agg["pred_esv"]).clamp_min(1e-6)
        agg["pred_ef"] = (100.0 * agg["pred_sv"] / agg["pred_edv"].clamp_min(1e-6)).clamp(0.0, 100.0)

    if "sigma_ef" in out and "pred_ef" in out:
        pred = out["pred_ef"].reshape(bsz, num_clips)
        sig = out["sigma_ef"].reshape(bsz, num_clips)
        agg["sigma_ef"] = torch.sqrt((sig ** 2).mean(dim=1) + pred.var(dim=1, unbiased=False) + 1e-6)
        agg["clip_ef_std"] = pred.std(dim=1, unbiased=False)
        agg["clip_edv_std"] = out["pred_edv"].reshape(bsz, num_clips).std(dim=1, unbiased=False)
        agg["clip_esv_std"] = out["pred_esv"].reshape(bsz, num_clips).std(dim=1, unbiased=False)

    if "ef_bucket_logits" in out:
        probs = torch.softmax(out["ef_bucket_logits"].reshape(bsz, num_clips, -1), dim=-1).mean(dim=1)
        agg["ef_bucket_logits"] = torch.log(probs.clamp_min(1e-8))

    for key in ["ed_logits", "es_logits", "volume_curve", "mu_v", "ed_weights", "es_weights"]:
        if key in out and out[key].shape[0] == bsz * num_clips:
            vals = out[key].reshape(bsz, num_clips, *out[key].shape[1:])
            agg[key] = vals.mean(dim=1)

    return agg


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device) -> tuple[dict[str, float], list[dict]]:
    model.eval()
    rows = []
    for batch in tqdm(loader, desc="val", leave=False):
        batch = batch_to_device(batch, device)
        if "video_clips" in batch:
            clips = batch["video_clips"]  # [B,K,C,T,H,W]
            bsz, num_clips = clips.shape[:2]
            flat_video = clips.reshape(bsz * num_clips, *clips.shape[2:])
            flat_phase = batch.get("phase_seq_clips")
            if flat_phase is not None:
                flat_phase = flat_phase.reshape(bsz * num_clips, *flat_phase.shape[2:])
            # VAL/TEST must not use GT ED/ES-derived phase_seq as model input.
            # The model will internally create an annotation-free uniform phase proxy.
            out_clip = model(flat_video, phase_seq=None)
            out = _aggregate_multiclip_outputs(out_clip, bsz, num_clips)
            # Use first clip metadata arrays for visualization bookkeeping.
            if "sampled_indices_clips" in batch:
                batch["sampled_indices"] = batch["sampled_indices_clips"][:, 0]
            if "phase_seq_clips" in batch:
                batch["phase_seq"] = batch["phase_seq_clips"][:, 0]
        else:
            # VAL/TEST must not use GT ED/ES-derived phase_seq as model input.
            out = model(batch["video"], phase_seq=None)
        rows.extend(prediction_rows(out, batch))
    df = pd.DataFrame(rows)
    metrics = compute_metrics(df)
    return metrics, rows


def prediction_rows(out: dict[str, torch.Tensor], batch: dict[str, Any]) -> list[dict[str, Any]]:
    probs = torch.softmax(out["ef_bucket_logits"], dim=1).detach().cpu()
    pred_bucket = probs.argmax(dim=1)
    pred_ed = out["ed_logits"].argmax(dim=1).detach().cpu()
    pred_es = out["es_logits"].argmax(dim=1).detach().cpu()
    rows = []
    bsz = out["pred_ef"].shape[0]
    gt_bucket = ef_bucket_tensor(batch["gt_ef"]).detach().cpu()
    for i in range(bsz):
        gt_ef = float(batch["gt_ef"][i].detach().cpu())
        pred_ef = float(out["pred_ef"][i].detach().cpu())
        sigma_ef = float(out.get("sigma_ef", torch.ones_like(out["pred_ef"]))[i].detach().cpu())
        ed_w = out.get("ed_weights")
        es_w = out.get("es_weights")
        curve = out.get("volume_curve", out.get("mu_v"))
        curve_i = curve[i] if curve is not None else None
        row = {
            "case_id": batch["case_id"][i],
            "video_path": batch["video_path"][i],
            "split": batch["split"][i],
            "raw_gt_edv": float(batch["raw_edv"][i].detach().cpu()),
            "raw_gt_esv": float(batch["raw_esv"][i].detach().cpu()),
            "gt_edv": float(batch["edv"][i].detach().cpu()),
            "gt_esv": float(batch["esv"][i].detach().cpu()),
            "gt_sv": float(batch["sv"][i].detach().cpu()),
            "gt_ef": gt_ef,
            "gt_ef_raw_label": float(batch["ef_raw_label"][i].detach().cpu()),
            "gt_ef_from_volume": float(batch["ef_from_volume"][i].detach().cpu()),
            "raw_ed_frame": int(batch["raw_ed_frame"][i].detach().cpu()),
            "raw_es_frame": int(batch["raw_es_frame"][i].detach().cpu()),
            "raw_ed_area": float(batch["raw_ed_area"][i].detach().cpu()),
            "raw_es_area": float(batch["raw_es_area"][i].detach().cpu()),
            "area_ratio_es_ed": float(batch.get("area_ratio_es_ed", torch.full_like(batch["gt_ef"], float("nan")))[i].detach().cpu()),
            "has_tracing": bool(batch["has_tracing"][i].detach().cpu()),
            "frame_count": int(batch.get("frame_count", torch.zeros_like(batch["raw_ed_frame"]))[i].detach().cpu()),
            "fps": float(batch.get("fps", torch.zeros_like(batch["gt_ef"]))[i].detach().cpu()),
            "ed_es_frame_distance": int(batch.get("ed_es_frame_distance", torch.zeros_like(batch["raw_ed_frame"]))[i].detach().cpu()),
            "cycle_length_proxy_frames": float(batch.get("cycle_length_proxy_frames", torch.zeros_like(batch["gt_ef"]))[i].detach().cpu()),
            "cycle_length_proxy_sec": float(batch.get("cycle_length_proxy_sec", torch.zeros_like(batch["gt_ef"]))[i].detach().cpu()),
            "phase_coverage_score": float(batch.get("phase_coverage_score", torch.zeros_like(batch["gt_ef"]))[i].detach().cpu()),
            "pred_edv": float(out["pred_edv"][i].detach().cpu()),
            "pred_esv": float(out["pred_esv"][i].detach().cpu()),
            "pred_sv": float(out["pred_sv"][i].detach().cpu()),
            "pred_ef": pred_ef,
            "aux_pred_ef": float(out.get("aux_pred_ef", out["pred_ef"])[i].detach().cpu()),
            "pooled_edv": float(out.get("pooled_edv", out["pred_edv"])[i].detach().cpu()),
            "pooled_esv": float(out.get("pooled_esv", out["pred_esv"])[i].detach().cpu()),
            "pooled_ef": float(out.get("pooled_ef", out["pred_ef"])[i].detach().cpu()),
            "curve_edv": float(out.get("curve_edv", out["pred_edv"])[i].detach().cpu()),
            "curve_esv": float(out.get("curve_esv", out["pred_esv"])[i].detach().cpu()),
            "curve_ef": float(out.get("curve_ef", out["pred_ef"])[i].detach().cpu()),
            "hybrid_alpha": float(out.get("hybrid_alpha", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "hybrid_gate_edv": float(out.get("hybrid_gate_edv", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "hybrid_gate_esv": float(out.get("hybrid_gate_esv", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "branch_disagreement": float(out.get("branch_disagreement", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "phase_attention_entropy": float(out.get("phase_attention_entropy", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "phase_beta": float(out.get("phase_beta", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "gt_bucket": int(gt_bucket[i]),
            "pred_bucket": int(pred_bucket[i]),
            "prob_low": float(probs[i, 0]),
            "prob_mid": float(probs[i, 1]),
            "prob_preserved": float(probs[i, 2]),
            "gt_ed_index": int(batch["ed_index_seq"][i].detach().cpu()),
            "gt_es_index": int(batch["es_index_seq"][i].detach().cpu()),
            "pred_ed_index": int(pred_ed[i]),
            "pred_es_index": int(pred_es[i]),
            "sigma_ef": sigma_ef,
            "clip_ef_std": float(out.get("clip_ef_std", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "clip_edv_std": float(out.get("clip_edv_std", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "clip_esv_std": float(out.get("clip_esv_std", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "ed_weight_entropy": float(out.get("ed_weight_entropy", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "es_weight_entropy": float(out.get("es_weight_entropy", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "phase_confidence": float(out.get("phase_confidence", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "uncertainty_difficulty": float(out.get("uncertainty_difficulty", out.get("sigma_ef", torch.ones_like(out["pred_ef"])))[i].detach().cpu()),
            "self_curve_disagreement": float(out.get("self_curve_disagreement", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "localization_gate_edv": float(out.get("localization_gate_edv", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "localization_gate_esv": float(out.get("localization_gate_esv", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "spatial_entropy": float(out.get("spatial_entropy", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "phase_selection_temperature": float(out.get("phase_selection_temperature", torch.zeros_like(out["pred_ef"]))[i].detach().cpu()),
            "volume_curve_range": float((curve_i.max() - curve_i.min()).detach().cpu()) if curve_i is not None else float("nan"),
            "volume_curve_smoothness": float((curve_i[1:] - curve_i[:-1]).abs().mean().detach().cpu()) if curve_i is not None and curve_i.numel() > 1 else float("nan"),
            "ed_weights_json": _json_1d(ed_w[i] if ed_w is not None else None),
            "es_weights_json": _json_1d(es_w[i] if es_w is not None else None),
            "volume_curve_json": _json_1d(curve_i),
            "phase_seq_json": _json_1d(batch.get("phase_seq", torch.empty(0, device=out["pred_ef"].device))[i] if "phase_seq" in batch else None),
            "sampled_indices_json": _json_1d(batch.get("sampled_indices", torch.empty(0, device=out["pred_ef"].device))[i] if "sampled_indices" in batch else None),
        }
        row["abs_err_edv"] = abs(row["gt_edv"] - row["pred_edv"])
        row["abs_err_esv"] = abs(row["gt_esv"] - row["pred_esv"])
        row["abs_err_sv"] = abs(row["gt_sv"] - row["pred_sv"])
        row["abs_err_ef"] = abs(row["gt_ef"] - row["pred_ef"])
        row["ef_interval_low"] = pred_ef - 1.96 * sigma_ef
        row["ef_interval_high"] = pred_ef + 1.96 * sigma_ef
        row["interval_cross_40"] = row["ef_interval_low"] <= 40 <= row["ef_interval_high"]
        row["interval_cross_50"] = row["ef_interval_low"] <= 50 <= row["ef_interval_high"]
        row["risk_decision"] = risk_decision(pred_ef, sigma_ef, float(probs[i].max()))
        row["failure_type"] = failure_type(gt_ef, pred_ef, row["abs_err_ef"])
        rows.append(row)
    return rows


def weighted_score(metrics: dict[str, float], weights: dict[str, float] | None, default_key: str = "MAE_EF") -> float:
    if not weights:
        return float(metrics.get(default_key, float("inf")))
    score = 0.0
    for key, weight in weights.items():
        try:
            value = float(metrics.get(key, 0.0))
        except Exception:
            value = 0.0
        if value != value or value == float("inf") or value == float("-inf"):
            value = 0.0
        score += float(weight) * value
    return float(score)


def save_ckpt(path: Path, model: torch.nn.Module, cfg: dict, epoch: int, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "metrics": metrics}, path)


def make_scheduler(optimizer, cfg: dict, updates_per_epoch: int):
    sched = str(cfg["train"].get("scheduler", "none")).lower()
    if sched not in {"cosine", "warmup_cosine"}:
        return None
    epochs = int(cfg["train"].get("epochs", 100))
    warmup_epochs = int(cfg["train"].get("warmup_epochs", 0))
    total = max(1, epochs * updates_per_epoch)
    warmup = max(0, warmup_epochs * updates_per_epoch)
    min_lr_ratio = float(cfg["train"].get("min_lr_ratio", 0.05))
    def lr_lambda(step: int):
        if warmup > 0 and step < warmup:
            return max((step + 1) / warmup, 1e-8)
        progress = (step - warmup) / max(total - warmup, 1)
        return min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    print(f"[scheduler] cosine enabled: updates_per_epoch={updates_per_epoch}, warmup_updates={warmup}, total_updates={total}")
    return LambdaLR(optimizer, lr_lambda)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()

    project_root = get_project_root()
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else project_root / args.config
    cfg = load_cfg(cfg_path)
    if args.run_name:
        cfg["experiment"]["run_name"] = args.run_name
    set_seed(int(cfg["experiment"].get("seed", 3407)))

    run_name = cfg["experiment"]["run_name"]
    out_dir = project_root / cfg["experiment"].get("output_root", "outputs") / run_name
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg_path, out_dir / "config.yaml")

    train_loader = make_echonet_loader(cfg, "TRAIN")
    val_loader = make_echonet_loader(cfg, "VAL")
    print(f"train={len(train_loader.dataset)}, val={len(val_loader.dataset)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = {**cfg["model"], **{k: cfg["data"][k] for k in ["seq_len", "max_seq_len"]}}
    model = EchoHFRiskModel(model_cfg).to(device)

    ckpt_path = cfg["model"].get("pretrained_backbone_path")
    if ckpt_path:
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_absolute():
            ckpt_path = project_root / ckpt_path
        load_backbone_from_checkpoint(model, ckpt_path)
    apply_partial_freeze(model.backbone, cfg)

    optimizer = torch.optim.AdamW(make_param_groups(model, cfg), weight_decay=float(cfg["train"].get("weight_decay", 1e-4)))
    grad_accum = int(cfg["train"].get("grad_accum_steps", 1))
    updates_per_epoch = max(1, math.ceil(len(train_loader) / max(grad_accum, 1)))
    scheduler = make_scheduler(optimizer, cfg, updates_per_epoch)
    scaler = GradScaler(enabled=bool(cfg["train"].get("mixed_precision", True)) and device.type == "cuda")
    clinical_loss = ClinicalAsymmetricLoss()
    uncertainty_loss = HeteroscedasticGaussianNLL()

    best_trackers = {
        "clinical": {"score": float("inf"), "epoch": -1, "path": ckpt_dir / "best_clinical.pt"},
        "mae": {"score": float("inf"), "epoch": -1, "path": ckpt_dir / "best_mae.pt"},
        "lowef": {"score": float("inf"), "epoch": -1, "path": ckpt_dir / "best_lowef.pt"},
    }
    history = []
    save_every = int(cfg["train"].get("save_every", 0) or 0)

    for epoch in range(1, int(cfg["train"].get("epochs", 100)) + 1):
        model.train()
        phase_tau = get_phase_selection_tau(epoch, cfg)
        phase_drop = get_phase_dropout_prob(epoch, cfg)
        set_model_phase_temperature(model, phase_tau)
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch} tau={phase_tau:.2f} pdrop={phase_drop:.2f}")
        for step, batch in enumerate(pbar, start=1):
            batch = batch_to_device(batch, device)
            with autocast(enabled=scaler.is_enabled()):
                out = _model_forward(model, batch, epoch=epoch, cfg=cfg)
                loss, loss_items = stage2_structured_loss(out, batch, cfg["loss"], epoch=epoch)
                loss = loss + cfg["loss"].get("clinical_asymmetric_weight", 0.0) * clinical_loss(out["pred_ef"], batch["gt_ef"])
                loss = loss + cfg["loss"].get("uncertainty_ef", 0.0) * uncertainty_loss(out["pred_ef"], batch["gt_ef"], out["sigma_ef"])
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if (step % grad_accum == 0) or (step == len(train_loader)):
                if float(cfg["train"].get("grad_clip", 0.0)) > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"].get("grad_clip", 1.0)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
            running += float(loss.detach().cpu()) * grad_accum
            if step % int(cfg["train"].get("log_every", 20)) == 0:
                mon = _training_monitors(out, batch, loss_items)
                pbar.set_postfix(
                    loss=running / step,
                    ef=f'{loss_items.get("loss_ef", 0.0):.3f}',
                    ratio=f'{loss_items.get("loss_volume_ratio", 0.0):.3f}',
                    ed=f'{mon.get("ed_acc", 0.0):.2f}',
                    es=f'{mon.get("es_acc", 0.0):.2f}',
                    conf=f'{mon.get("phase_conf", 0.0):.2f}',
                    selfw=f'{mon.get("self_w", 0.0):.2f}',
                    bias=f'{mon.get("ef_bias", 0.0):+.2f}',
                    tau=f'{mon.get("tau", 0.0):.2f}',
                )

        metrics, rows = evaluate(model, val_loader, device)
        score = clinical_score(metrics, cfg["train"].get("clinical_score_weights"))
        lowef = weighted_score(metrics, cfg["train"].get("lowef_score_weights"), default_key="EF_lt_40_MAE")
        metrics["clinical_score"] = score
        metrics["lowef_score"] = lowef
        metrics["epoch"] = epoch
        history.append(metrics.copy())
        print("epoch=" + str(epoch) + " metrics=" + json.dumps(metrics, ensure_ascii=False))

        pd.DataFrame(rows, columns=PRED_FIELDS).to_csv(out_dir / "predictions_val_latest.csv", index=False, encoding="utf-8")
        pd.DataFrame(history).to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8")
        save_ckpt(ckpt_dir / "latest.pt", model, cfg, epoch, metrics)
        if save_every > 0 and epoch % save_every == 0:
            save_ckpt(ckpt_dir / f"epoch_{epoch:03d}.pt", model, cfg, epoch, metrics)

        clinical = float(metrics["clinical_score"])
        if clinical < best_trackers["clinical"]["score"]:
            best_trackers["clinical"].update(score=clinical, epoch=epoch)
            save_ckpt(best_trackers["clinical"]["path"], model, cfg, epoch, metrics)
            save_ckpt(ckpt_dir / "best.pt", model, cfg, epoch, metrics)
            pd.DataFrame(rows, columns=PRED_FIELDS).to_csv(out_dir / "predictions_val_best_clinical.csv", index=False, encoding="utf-8")
            save_json(out_dir / "best_clinical_metrics.json", metrics)
            save_json(out_dir / "best_metrics.json", metrics)
            print(f"new best_clinical: epoch={epoch}, clinical_score={clinical:.4f}")

        mae_score = float(metrics.get("MAE_EF", float("inf")))
        if mae_score < best_trackers["mae"]["score"]:
            best_trackers["mae"].update(score=mae_score, epoch=epoch)
            save_ckpt(best_trackers["mae"]["path"], model, cfg, epoch, metrics)
            pd.DataFrame(rows, columns=PRED_FIELDS).to_csv(out_dir / "predictions_val_best_mae.csv", index=False, encoding="utf-8")
            save_json(out_dir / "best_mae_metrics.json", metrics)
            print(f"new best_mae: epoch={epoch}, MAE_EF={mae_score:.4f}")

        if lowef < best_trackers["lowef"]["score"]:
            best_trackers["lowef"].update(score=lowef, epoch=epoch)
            save_ckpt(best_trackers["lowef"]["path"], model, cfg, epoch, metrics)
            pd.DataFrame(rows, columns=PRED_FIELDS).to_csv(out_dir / "predictions_val_best_lowef.csv", index=False, encoding="utf-8")
            save_json(out_dir / "best_lowef_metrics.json", metrics)
            print(f"new best_lowef: epoch={epoch}, lowef_score={lowef:.4f}")

        summary = {k: {"score": float(v["score"]), "epoch": int(v["epoch"]), "path": str(v["path"])} for k, v in best_trackers.items()}
        save_json(out_dir / "best_summary.json", summary)

    print("done. best trackers:")
    for name, item in best_trackers.items():
        print(f"  {name}: epoch={item['epoch']}, score={item['score']:.4f}, path={item['path']}")
    print(f"out_dir={out_dir}")


if __name__ == "__main__":
    main()
