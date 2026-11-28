from __future__ import annotations

import argparse
import csv
import json
import shutil
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(os.environ.get("ECHOHF_PROJECT_ROOT", Path.cwd()))
if not (ROOT / "configs").exists():
    ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.echonet_dataset import EchoNetDataset, ef_bucket
from src.eval.metrics import compute_metrics
from src.eval.risk_stratifier import failure_type, risk_decision
from src.losses.clinical_losses import ClinicalAsymmetricLoss
from src.losses.regression_losses import echonet_regression_loss
from src.losses.uncertainty_losses import HeteroscedasticGaussianNLL
from src.models.multitask_model import EchoHFRiskModel


PRED_FIELDS = [
    "case_id", "video_path", "split", "raw_gt_edv", "raw_gt_esv", "gt_edv", "gt_esv", "gt_sv", "gt_ef",
    "gt_ef_raw_label", "gt_ef_from_volume", "raw_ed_frame", "raw_es_frame", "raw_ed_area", "raw_es_area", "has_tracing",
    "pred_edv", "pred_esv", "pred_sv", "pred_ef", "aux_pred_ef",
    "abs_err_edv", "abs_err_esv", "abs_err_ef", "gt_bucket", "pred_bucket", "prob_low", "prob_mid", "prob_preserved",
    "gt_ed_index", "gt_es_index", "pred_ed_index", "pred_es_index", "sigma_ef", "ef_interval_low", "ef_interval_high",
    "interval_cross_40", "interval_cross_50", "gp_difficulty", "u_ed", "u_es", "phase_entropy", "quality_score",
    "quality_level", "risk_decision", "failure_type",
]


def load_cfg(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_loader(cfg: dict, split: str, debug_limit: int | None) -> DataLoader:
    d = cfg["data"]
    ds = EchoNetDataset(
        d["filelist_csv"],
        d["video_dir"],
        split=split,
        num_frames=d["num_frames"],
        image_size=d["image_size"],
        debug=debug_limit is not None,
        debug_limit=debug_limit,
        skip_invalid_volume=d.get("skip_invalid_volume", True),
        swap_if_reversed=d.get("swap_if_reversed", False),
        volume_tracings_csv=d.get("volume_tracings_csv"),
        force_include_ed_es=d.get("force_include_ed_es", False),
        sampling_mode=d.get("sampling_mode", "uniform"),
    )
    return DataLoader(ds, batch_size=d.get("batch_size", 2), shuffle=(split == "TRAIN"), num_workers=d.get("num_workers", 0))


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def _save_curve_artifact(curves_dir: Path, row: dict[str, Any], out: dict[str, torch.Tensor], batch: dict[str, Any], i: int) -> None:
    curves_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        curves_dir / f"{row['case_id']}.npz",
        case_id=row["case_id"],
        mu_v=out["mu_v"][i].detach().cpu().numpy(),
        pi_ed=torch.softmax(out["ed_logits"][i], dim=0).detach().cpu().numpy(),
        pi_es=torch.softmax(out["es_logits"][i], dim=0).detach().cpu().numpy(),
        w_ed=out["ed_weights"][i].detach().cpu().numpy(),
        w_es=out["es_weights"][i].detach().cpu().numpy(),
        sampled_indices=batch["sampled_indices"][i].detach().cpu().numpy(),
        summary=np.array([json.dumps(row, ensure_ascii=False)], dtype=str),
    )


def prediction_rows(out: dict[str, torch.Tensor], batch: dict[str, Any], curves_dir: Path | None = None) -> list[dict[str, Any]]:
    probs = torch.softmax(out["ef_bucket_logits"], dim=1).detach().cpu()
    pred_bucket = probs.argmax(dim=1)
    pred_ed = out["ed_logits"].argmax(dim=1).detach().cpu()
    pred_es = out["es_logits"].argmax(dim=1).detach().cpu()
    phase_p = torch.softmax(out["ed_logits"], dim=1) + torch.softmax(out["es_logits"], dim=1)
    phase_entropy = (-(phase_p.clamp_min(1e-6) * phase_p.clamp_min(1e-6).log()).sum(dim=1)).detach().cpu()
    rows = []
    bsz = out["pred_ef"].shape[0]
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
            "gt_bucket": int(ef_bucket(batch["gt_ef"])[i].detach().cpu()),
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
            "gp_difficulty": "", "u_ed": "", "u_es": "", "phase_entropy": float(phase_entropy[i]),
            "quality_score": "", "quality_level": "",
        }
        row["abs_err_edv"] = abs(row["gt_edv"] - row["pred_edv"])
        row["abs_err_esv"] = abs(row["gt_esv"] - row["pred_esv"])
        row["abs_err_ef"] = abs(row["gt_ef"] - row["pred_ef"])
        row["risk_decision"] = risk_decision(pred_ef, sigma_ef, float(probs[i].max()))
        row["failure_type"] = failure_type(gt_ef, pred_ef, row["abs_err_ef"])
        if curves_dir is not None:
            _save_curve_artifact(curves_dir, row, out, batch, i)
        rows.append(row)
    return rows


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, curves_dir: Path | None = None) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            batch = batch_to_device(batch, device)
            out = model(batch["video"])
            rows.extend(prediction_rows(out, batch, curves_dir))
    df = pd.DataFrame(rows)
    return compute_metrics(df), rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_echonet.yaml")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    cfg = load_cfg(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    if args.debug and "debug_64" not in str(args.config) and "64" not in str(args.run_name or ""):
        cfg["data"]["num_frames"] = 32
        cfg["data"]["seq_len"] = 32
        cfg["data"]["debug"] = True
        cfg["train"]["epochs"] = 1
    run_name = args.run_name or cfg["experiment"]["run_name"]
    out_dir = ROOT / cfg["experiment"].get("output_root", "outputs") / run_name
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / args.config, out_dir / "config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "TRAIN", cfg["data"].get("debug_train_samples") if cfg["data"].get("debug") else None)
    val_loader = make_loader(cfg, "VAL", cfg["data"].get("debug_val_samples") if cfg["data"].get("debug") else None)
    model_cfg = {**cfg["model"], **{k: cfg["data"][k] for k in ["seq_len", "max_seq_len"]}, "freeze_backbone": cfg["model"].get("freeze_backbone", True)}
    model = EchoHFRiskModel(model_cfg).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["train"].get("learning_rate", 1e-4))
    clinical_loss = ClinicalAsymmetricLoss()
    uncertainty_loss = HeteroscedasticGaussianNLL()
    log_every = int(cfg["train"].get("log_every", 20))
    first_batch_printed = False
    print(f"train samples={len(train_loader.dataset)}, val samples={len(val_loader.dataset)}")
    print(f"num_frames={cfg['data']['num_frames']}, seq_len={cfg['data']['seq_len']}")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "metrics.csv"
    best_metric_name = cfg["train"].get("save_best_metric", "MAE_EF")
    best_mode = cfg["train"].get("save_best_mode", "min")
    best_value = float("inf") if best_mode == "min" else -float("inf")
    best_epoch = -1

    metrics_rows = []

    for epoch in range(cfg["train"].get("epochs", 1)):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)

            out = model(batch["video"])

            if not first_batch_printed:
                print(f"batch video shape={tuple(batch['video'].shape)}")
                print(
                    f"ed_index_seq sample={batch['ed_index_seq'][:4].detach().cpu().tolist()}, "
                    f"es_index_seq sample={batch['es_index_seq'][:4].detach().cpu().tolist()}"
                )
                print(f"output pred_ef shape={tuple(out['pred_ef'].shape)}, mu_v shape={tuple(out['mu_v'].shape)}")
                first_batch_printed = True

            loss, _ = echonet_regression_loss(out, batch, cfg["loss"])
            loss = loss + cfg["loss"].get("clinical_asymmetric_weight", 0.5) * clinical_loss(
                out["pred_ef"], batch["gt_ef"]
            )
            loss = loss + cfg["loss"].get("uncertainty_ef", 0.0) * uncertainty_loss(
                out["pred_ef"], batch["gt_ef"], out["sigma_ef"]
            )

            if torch.isnan(loss) or torch.isinf(loss):
                print("NaN/Inf loss detected. Skipping step.", flush=True)
                continue

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

            batch_size = batch["video"].shape[0]
            train_loss_sum += float(loss.detach().cpu()) * batch_size
            train_count += batch_size

            if step % log_every == 0:
                print(
                    f"epoch={epoch + 1} step={step}/{len(train_loader)} "
                    f"loss={float(loss.detach().cpu()):.4f} "
                    f"lr={opt.param_groups[0]['lr']:.2e}",
                    flush=True,
                )

        train_loss = train_loss_sum / max(train_count, 1)

        # Per-epoch validation. Do not save curves every epoch to avoid huge output.
        val_metrics, _ = evaluate(model, val_loader, device, curves_dir=None)

        epoch_row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **val_metrics,
        }
        metrics_rows.append(epoch_row)

        pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False, encoding="utf-8")

        latest_path = ckpt_dir / "latest.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "cfg": cfg,
                "epoch": epoch + 1,
                "metrics": val_metrics,
            },
            latest_path,
        )

        current_value = float(val_metrics.get(best_metric_name, float("inf")))
        is_better = current_value < best_value if best_mode == "min" else current_value > best_value

        if is_better:
            best_value = current_value
            best_epoch = epoch + 1
            best_path = ckpt_dir / "best.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "epoch": epoch + 1,
                    "metrics": val_metrics,
                },
                best_path,
            )
            print(
                f"[best] epoch={best_epoch} {best_metric_name}={best_value:.6f} saved to {best_path}",
                flush=True,
            )

        print(
            "epoch metrics="
            + json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    **val_metrics,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    # Final evaluation uses best checkpoint.
    best_path = ckpt_dir / "best.pt"
    if best_path.exists():
        try:
            ckpt = torch.load(best_path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"loaded best checkpoint from epoch={ckpt.get('epoch', 'unknown')}", flush=True)

    final_metrics, rows = evaluate(model, val_loader, device, out_dir / "curves")
    pd.DataFrame(rows, columns=PRED_FIELDS).to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")

    with (out_dir / "final_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=2)

    print("final metrics=" + json.dumps(final_metrics, ensure_ascii=False))
    print(f"best_epoch={best_epoch}, best_{best_metric_name}={best_value}")
    print(f"outputs={out_dir}")


if __name__ == "__main__":
    main()
