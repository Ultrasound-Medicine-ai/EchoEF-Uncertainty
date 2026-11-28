from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

ROOT = Path(os.environ.get("ECHOHF_PROJECT_ROOT", Path.cwd()))
if not (ROOT / "configs").exists():
    ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cactus_dataset import CactusQualityDataset
from src.models.quality_head import QualityHead


def load_cfg(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/train_quality_cactus.yaml")
    p.add_argument("--run_name", default=None)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    cfg = load_cfg(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    d = cfg["data"]
    ds = CactusQualityDataset(d["quality_csv"], d.get("image_size", 112), args.debug or d.get("debug", False), d.get("debug_samples", 16))
    loader = DataLoader(ds, batch_size=d.get("batch_size", 4), shuffle=True, num_workers=d.get("num_workers", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QualityHead(num_levels=cfg["model"].get("num_levels", 3), hidden_dim=cfg["model"].get("hidden_dim", 64)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"].get("learning_rate", 1e-4))
    rows = []
    for _ in range(cfg["train"].get("epochs", 1)):
        model.train()
        for batch in loader:
            image = batch["image"].to(device)
            target_score = batch["quality_score"].to(device)
            target_level = batch["quality_level"].to(device).clamp_min(0).clamp_max(cfg["model"].get("num_levels", 3) - 1)
            out = model(image)
            loss = F.smooth_l1_loss(out["quality_score"], target_score) + F.cross_entropy(out["quality_level_logits"], target_level)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = model(batch["image"].to(device))
            pred_level = out["quality_level_logits"].argmax(dim=1).cpu()
            for i, path in enumerate(batch["path"]):
                rows.append({
                    "path": path,
                    "quality_score": float(out["quality_score"][i].cpu()),
                    "quality_level": int(pred_level[i]),
                    "gt_quality_score": float(batch["quality_score"][i]),
                    "gt_quality_level": int(batch["quality_level"][i]),
                })
    run_name = args.run_name or cfg["experiment"].get("run_name", "quality_debug")
    out_dir = ROOT / cfg["experiment"].get("output_root", "outputs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "quality_predictions.csv", index=False, encoding="utf-8")
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"samples": len(rows)}, f, indent=2)
    print(f"quality samples={len(ds)}, outputs={out_dir}")


if __name__ == "__main__":
    main()
