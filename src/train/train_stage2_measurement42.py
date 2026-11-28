from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.echonet_dataset_stage42 import ef_bucket_tensor
from src.eval.metrics import compute_metrics
from src.eval.risk_stratifier import failure_type, risk_decision
from src.losses.clinical_losses import ClinicalAsymmetricLoss
from src.losses.stage2_losses42 import stage2_structured_loss
from src.losses.uncertainty_losses import HeteroscedasticGaussianNLL
from src.models.multitask_model42 import EchoHFRiskModel
from src.train.common_stage42 import (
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
    "gt_ef_raw_label", "gt_ef_from_volume", "raw_ed_frame", "raw_es_frame", "raw_ed_area", "raw_es_area", "has_tracing",
    "pred_edv", "pred_esv", "pred_sv", "pred_ef", "aux_pred_ef",
    "abs_err_edv", "abs_err_esv", "abs_err_sv", "abs_err_ef", "gt_bucket", "pred_bucket", "prob_low", "prob_mid", "prob_preserved",
    "gt_ed_index", "gt_es_index", "pred_ed_index", "pred_es_index", "sigma_ef", "ef_interval_low", "ef_interval_high",
    "interval_cross_40", "interval_cross_50", "risk_decision", "failure_type",
]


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
        sigma_ef = float(out["sigma_ef"][i].detach().cpu())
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
            "has_tracing": bool(batch["has_tracing"][i].detach().cpu()),
            "pred_edv": float(out["pred_edv"][i].detach().cpu()),
            "pred_esv": float(out["pred_esv"][i].detach().cpu()),
            "pred_sv": float(out["pred_sv"][i].detach().cpu()),
            "pred_ef": pred_ef,
            "aux_pred_ef": float(out["aux_pred_ef"][i].detach().cpu()),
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
            "ef_interval_low": pred_ef - 1.96 * sigma_ef,
            "ef_interval_high": pred_ef + 1.96 * sigma_ef,
            "interval_cross_40": (pred_ef - 1.96 * sigma_ef) <= 40 <= (pred_ef + 1.96 * sigma_ef),
            "interval_cross_50": (pred_ef - 1.96 * sigma_ef) <= 50 <= (pred_ef + 1.96 * sigma_ef),
        }
        row["abs_err_edv"] = abs(row["gt_edv"] - row["pred_edv"])
        row["abs_err_esv"] = abs(row["gt_esv"] - row["pred_esv"])
        row["abs_err_sv"] = abs(row["gt_sv"] - row["pred_sv"])
        row["abs_err_ef"] = abs(row["gt_ef"] - row["pred_ef"])
        row["risk_decision"] = risk_decision(pred_ef, sigma_ef, float(probs[i].max()))
        row["failure_type"] = failure_type(gt_ef, pred_ef, row["abs_err_ef"])
        rows.append(row)
    return rows


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device) -> tuple[dict[str, float], list[dict]]:
    model.eval()
    rows = []
    for batch in tqdm(loader, desc="val", leave=False):
        batch = batch_to_device(batch, device)
        out = model(batch["video"])
        rows.extend(prediction_rows(out, batch))
    df = pd.DataFrame(rows)
    metrics = compute_metrics(df)
    return metrics, rows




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
    scaler = GradScaler(enabled=bool(cfg["train"].get("mixed_precision", True)) and device.type == "cuda")
    grad_accum = int(cfg["train"].get("grad_accum_steps", 1))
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
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, batch in enumerate(pbar, start=1):
            batch = batch_to_device(batch, device)
            with autocast(enabled=scaler.is_enabled()):
                out = model(batch["video"])
                loss, loss_items = stage2_structured_loss(out, batch, cfg["loss"])
                loss = loss + cfg["loss"].get("clinical_asymmetric_weight", 0.0) * clinical_loss(out["pred_ef"], batch["gt_ef"])
                loss = loss + cfg["loss"].get("uncertainty_ef", 0.0) * uncertainty_loss(out["pred_ef"], batch["gt_ef"], out["sigma_ef"])
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0:
                if float(cfg["train"].get("grad_clip", 0.0)) > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"].get("grad_clip", 1.0)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach().cpu()) * grad_accum
            if step % int(cfg["train"].get("log_every", 20)) == 0:
                pbar.set_postfix(loss=running / step, ef=loss_items.get("loss_ef", 0.0), esv=loss_items.get("loss_esv", 0.0))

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
