from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, random_split

ROOT = Path(os.environ.get("ECHOHF_PROJECT_ROOT", Path.cwd()))
if not (ROOT / "configs").exists():
    ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.camus_dataset import CAMUSDataset
from src.losses.segmentation_losses import CombinedSegLoss, dice_score
from src.models.segmentation_head import StaticImageSegModel
from src.vis.visualize_segmentation import save_segmentation_overlay


def load_cfg(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/train_multitask.yaml")
    p.add_argument("--run_name", default=None)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    cfg = load_cfg(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    d = cfg["data"]
    debug = args.debug or d.get("debug", False)
    ds = CAMUSDataset(d["camus_root"], image_size=d.get("image_size", 112), debug=debug, debug_patients=d.get("debug_patients", 4))
    val_n = max(1, len(ds) // 4) if len(ds) > 1 else 0
    train_n = len(ds) - val_n
    train_ds, val_ds = random_split(ds, [train_n, val_n], generator=torch.Generator().manual_seed(3407)) if val_n else (ds, ds)
    train_loader = DataLoader(train_ds, batch_size=d.get("batch_size", 2), shuffle=True, num_workers=d.get("num_workers", 0))
    val_loader = DataLoader(val_ds, batch_size=d.get("batch_size", 2), shuffle=False, num_workers=d.get("num_workers", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StaticImageSegModel(out_size=d.get("image_size", 112)).to(device)
    loss_fn = CombinedSegLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"].get("learning_rate", 1e-4))
    first_shape = ""
    for _ in range(cfg["train"].get("epochs", 1)):
        model.train()
        for batch in train_loader:
            image_ed = batch["image_ed"].to(device); image_es = batch["image_es"].to(device)
            mask_ed = batch["mask_ed"].to(device); mask_es = batch["mask_es"].to(device)
            if not first_shape:
                first_shape = f"image_ed={tuple(image_ed.shape)}, mask_ed={tuple(mask_ed.shape)}"
            out = model(image_ed, image_es)
            loss = loss_fn(out["pred_mask_ed"], mask_ed) + loss_fn(out["pred_mask_es"], mask_es)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    rows = []
    run_name = args.run_name or cfg["experiment"].get("run_name", "camus_seg_debug")
    out_dir = ROOT / cfg["experiment"].get("output_root", "outputs") / run_name
    vis_dir = out_dir / "visualizations"; vis_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            image_ed = batch["image_ed"].to(device); image_es = batch["image_es"].to(device)
            mask_ed = batch["mask_ed"].to(device); mask_es = batch["mask_es"].to(device)
            out = model(image_ed, image_es)
            dice_ed = dice_score(out["pred_mask_ed"], mask_ed).item()
            dice_es = dice_score(out["pred_mask_es"], mask_es).item()
            for i, patient_id in enumerate(batch["patient_id"]):
                rows.append({"patient_id": patient_id, "view": batch["view"][i], "dice_ed": dice_ed, "dice_es": dice_es, "mean_dice": (dice_ed + dice_es) / 2})
                if len(rows) <= 8:
                    save_segmentation_overlay(image_ed[i].cpu(), mask_ed[i].cpu(), out["pred_mask_ed"][i].cpu(), vis_dir / f"{patient_id}_{batch['view'][i]}_ED_overlay.png", f"ED Dice {dice_ed:.3f}")
                    save_segmentation_overlay(image_es[i].cpu(), mask_es[i].cpu(), out["pred_mask_es"][i].cpu(), vis_dir / f"{patient_id}_{batch['view'][i]}_ES_overlay.png", f"ES Dice {dice_es:.3f}")
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    metrics = {"Dice_ED": sum(r["dice_ed"] for r in rows) / max(len(rows), 1), "Dice_ES": sum(r["dice_es"] for r in rows) / max(len(rows), 1)}
    metrics["Dice_mean"] = (metrics["Dice_ED"] + metrics["Dice_ES"]) / 2
    with (out_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys())); writer.writeheader(); writer.writerow(metrics)
    ckpt_dir = out_dir / "checkpoints"; ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg}, ckpt_dir / "latest.pt")
    print(f"train samples={len(train_ds)}, val samples={len(val_ds)}")
    print(f"batch {first_shape}")
    print(f"metrics={metrics}")
    print(f"outputs={out_dir}")


if __name__ == "__main__":
    main()
