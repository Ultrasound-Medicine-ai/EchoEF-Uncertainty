from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.losses.stage1_losses import stage1_ef_adapt_loss
from src.models.ef_adaptation_model import EFAdaptationModel
from src.train.common_stage import (
    batch_to_device,
    clinical_score,
    compute_ef_metrics,
    get_project_root,
    load_cfg,
    make_echonet_loader,
    make_param_groups,
    save_json,
    set_seed,
)


def rows_from_stage1(out: dict[str, torch.Tensor], batch: dict) -> list[dict]:
    probs = torch.softmax(out["ef_bucket_logits"], dim=1).detach().cpu()
    rows = []

    for i in range(out["pred_ef"].shape[0]):
        gt_ef = float(batch["gt_ef"][i].detach().cpu())
        pred_ef = float(out["pred_ef"][i].detach().cpu())

        rows.append(
            {
                "case_id": batch["case_id"][i],
                "video_path": batch["video_path"][i],
                "split": batch["split"][i],
                "gt_ef": gt_ef,
                "pred_ef": pred_ef,
                "abs_err_ef": abs(gt_ef - pred_ef),
                "gt_bucket": int(batch["bucket"][i].detach().cpu()),
                "pred_bucket": int(probs[i].argmax()),
                "prob_low": float(probs[i, 0]),
                "prob_mid": float(probs[i, 1]),
                "prob_preserved": float(probs[i, 2]),
                "gt_ed_index": int(batch["ed_index_seq"][i].detach().cpu()),
                "gt_es_index": int(batch["es_index_seq"][i].detach().cpu()),
                "pred_ed_index": int(out["ed_logits"][i].argmax().detach().cpu()),
                "pred_es_index": int(out["es_logits"][i].argmax().detach().cpu()),
            }
        )

    return rows


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> tuple[dict[str, float], list[dict]]:
    model.eval()
    rows = []

    for batch in tqdm(loader, desc="val", leave=False):
        batch = batch_to_device(batch, device)
        out = model(batch["video"])
        rows.extend(rows_from_stage1(out, batch))

    metrics = compute_ef_metrics(rows)
    return metrics, rows


def weighted_score(
    metrics: dict[str, float],
    weights: dict[str, float] | None,
    default_key: str = "MAE_EF",
) -> float:
    """Smaller is better. Supports arbitrary metric weights from YAML."""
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


def save_ckpt(
    path: Path,
    model: torch.nn.Module,
    cfg: dict,
    epoch: int,
    metrics: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": cfg,
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def make_scheduler(optimizer, cfg: dict, updates_per_epoch: int):
    sched = str(cfg["train"].get("scheduler", "none")).lower()
    if sched not in {"cosine", "cosine_warmup"}:
        return None

    epochs = int(cfg["train"].get("epochs", 80))
    total_updates = max(1, epochs * max(1, updates_per_epoch))
    warmup_updates = int(cfg["train"].get("warmup_epochs", 0)) * max(1, updates_per_epoch)
    min_ratio = float(cfg["train"].get("min_lr_ratio", 0.05))

    def lr_lambda(step: int) -> float:
        if warmup_updates > 0 and step < warmup_updates:
            return max(1e-8, float(step + 1) / float(warmup_updates))

        progress = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
        return float(min_ratio + (1.0 - min_ratio) * cosine)

    print(
        "[scheduler] cosine enabled: "
        f"updates_per_epoch={updates_per_epoch}, "
        f"warmup_updates={warmup_updates}, "
        f"total_updates={total_updates}"
    )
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

    model_cfg = {
        **cfg["model"],
        **{k: cfg["data"][k] for k in ["seq_len", "max_seq_len"] if k in cfg["data"]},
    }
    model = EFAdaptationModel(model_cfg).to(device)

    optimizer = torch.optim.AdamW(
        make_param_groups(model, cfg),
        weight_decay=float(cfg["train"].get("weight_decay", 1e-4)),
    )

    # Compatible with your current torch version.
    scaler = GradScaler(
        enabled=bool(cfg["train"].get("mixed_precision", True)) and device.type == "cuda"
    )

    grad_accum = int(cfg["train"].get("grad_accum_steps", 1))
    grad_accum = max(1, grad_accum)

    updates_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    scheduler = make_scheduler(optimizer, cfg, updates_per_epoch)

    best_trackers = {
        "clinical": {
            "score": float("inf"),
            "epoch": -1,
            "path": ckpt_dir / "best_clinical.pt",
        },
        "mae": {
            "score": float("inf"),
            "epoch": -1,
            "path": ckpt_dir / "best_mae.pt",
        },
        "lowef": {
            "score": float("inf"),
            "epoch": -1,
            "path": ckpt_dir / "best_lowef.pt",
        },
    }

    history = []
    save_every = int(cfg["train"].get("save_every", 0) or 0)
    log_every = int(cfg["train"].get("log_every", 20))
    grad_clip = float(cfg["train"].get("grad_clip", 0.0))

    for epoch in range(1, int(cfg["train"].get("epochs", 80)) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")

        for step, batch in enumerate(pbar, start=1):
            batch = batch_to_device(batch, device)

            with autocast(enabled=scaler.is_enabled()):
                out = model(batch["video"])
                loss, loss_items = stage1_ef_adapt_loss(out, batch, cfg["loss"])
                loss = loss / grad_accum

            scaler.scale(loss).backward()

            should_update = (step % grad_accum == 0) or (step == len(train_loader))

            if should_update:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                # Correct order:
                # 1. optimizer step
                # 2. scaler update
                # 3. scheduler step
                scaler.step(optimizer)
                scaler.update()

                if scheduler is not None:
                    scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            running += float(loss.detach().cpu()) * grad_accum

            if step % log_every == 0:
                pbar.set_postfix(
                    loss=running / step,
                    ef=loss_items.get("loss_ef", 0.0),
                )

        metrics, rows = evaluate(model, val_loader, device)

        score = clinical_score(metrics, cfg["train"].get("clinical_score_weights"))
        lowef = weighted_score(
            metrics,
            cfg["train"].get("lowef_score_weights"),
            default_key="EF_lt_40_MAE",
        )

        metrics["clinical_score"] = score
        metrics["lowef_score"] = lowef
        metrics["epoch"] = epoch

        history.append(metrics.copy())

        print(f"epoch={epoch} metrics={metrics}")

        pd.DataFrame(rows).to_csv(
            out_dir / "predictions_val_latest.csv",
            index=False,
            encoding="utf-8",
        )
        pd.DataFrame(history).to_csv(
            out_dir / "metrics.csv",
            index=False,
            encoding="utf-8",
        )

        save_ckpt(ckpt_dir / "latest.pt", model, cfg, epoch, metrics)

        if save_every > 0 and epoch % save_every == 0:
            save_ckpt(ckpt_dir / f"epoch_{epoch:03d}.pt", model, cfg, epoch, metrics)

        # 1. Best comprehensive clinical score.
        clinical = float(metrics["clinical_score"])
        if clinical < best_trackers["clinical"]["score"]:
            best_trackers["clinical"].update(score=clinical, epoch=epoch)
            save_ckpt(best_trackers["clinical"]["path"], model, cfg, epoch, metrics)
            save_ckpt(ckpt_dir / "best.pt", model, cfg, epoch, metrics)

            pd.DataFrame(rows).to_csv(
                out_dir / "predictions_val_best_clinical.csv",
                index=False,
                encoding="utf-8",
            )
            save_json(out_dir / "best_clinical_metrics.json", metrics)
            save_json(out_dir / "best_metrics.json", metrics)

            print(f"new best_clinical: epoch={epoch}, clinical_score={clinical:.4f}")

        # 2. Best average EF MAE.
        mae_score = float(metrics.get("MAE_EF", float("inf")))
        if mae_score < best_trackers["mae"]["score"]:
            best_trackers["mae"].update(score=mae_score, epoch=epoch)
            save_ckpt(best_trackers["mae"]["path"], model, cfg, epoch, metrics)

            pd.DataFrame(rows).to_csv(
                out_dir / "predictions_val_best_mae.csv",
                index=False,
                encoding="utf-8",
            )
            save_json(out_dir / "best_mae_metrics.json", metrics)

            print(f"new best_mae: epoch={epoch}, MAE_EF={mae_score:.4f}")

        # 3. Best low-EF-friendly score.
        if lowef < best_trackers["lowef"]["score"]:
            best_trackers["lowef"].update(score=lowef, epoch=epoch)
            save_ckpt(best_trackers["lowef"]["path"], model, cfg, epoch, metrics)

            pd.DataFrame(rows).to_csv(
                out_dir / "predictions_val_best_lowef.csv",
                index=False,
                encoding="utf-8",
            )
            save_json(out_dir / "best_lowef_metrics.json", metrics)

            print(f"new best_lowef: epoch={epoch}, lowef_score={lowef:.4f}")

        summary = {
            k: {
                "score": float(v["score"]),
                "epoch": int(v["epoch"]),
                "path": str(v["path"]),
            }
            for k, v in best_trackers.items()
        }
        save_json(out_dir / "best_summary.json", summary)

    print("done. best trackers:")
    for name, item in best_trackers.items():
        print(
            f"  {name}: epoch={item['epoch']}, "
            f"score={item['score']:.4f}, "
            f"path={item['path']}"
        )
    print(f"out_dir={out_dir}")


if __name__ == "__main__":
    main()