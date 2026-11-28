from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(os.environ.get("ECHOHF_PROJECT_ROOT", Path.cwd()))
if not (ROOT / "configs").exists():
    ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train.train_echonet import PRED_FIELDS, evaluate, make_loader
from src.models.multitask_model import EchoHFRiskModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--train_config", default="configs/train_echonet.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    with (ROOT / args.train_config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.debug:
        cfg["data"]["debug"] = True
        cfg["data"]["num_frames"] = 32
        cfg["data"]["seq_len"] = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = {**cfg["model"], **{k: cfg["data"][k] for k in ["seq_len", "max_seq_len"]}}
    model = EchoHFRiskModel(model_cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    loader = make_loader(cfg, "VAL", cfg["data"].get("debug_val_samples") if args.debug else None)
    metrics, rows = evaluate(model, loader, device)
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).parents[1]
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=PRED_FIELDS).to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8")
    print(f"eval samples={len(loader.dataset)}, outputs={output_dir}")


if __name__ == "__main__":
    main()
