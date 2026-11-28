from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.multitask_model import EchoHFRiskModel
from src.train.common_stage import apply_partial_freeze, get_project_root, load_backbone_from_checkpoint, load_cfg, make_echonet_loader, save_json, set_seed
from src.train.train_stage2_measurement import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="TEST", choices=["TRAIN", "VAL", "TEST"])
    parser.add_argument("--eval_num_clips", type=int, default=None)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    project_root = get_project_root()
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else project_root / args.config
    cfg = load_cfg(cfg_path)
    if args.eval_num_clips is not None:
        cfg.setdefault("data", {})["eval_num_clips"] = int(args.eval_num_clips)
    set_seed(int(cfg.get("experiment", {}).get("seed", 3407)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Pass full cfg so model/data settings are read consistently.
    model = EchoHFRiskModel(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded checkpoint={args.checkpoint}; missing={len(missing)}, unexpected={len(unexpected)}")
    apply_partial_freeze(model.backbone, cfg)

    loader = make_echonet_loader(cfg, args.split)
    print(f"eval split={args.split}, n={len(loader.dataset)}, eval_num_clips={cfg['data'].get('eval_num_clips', 1)}")
    metrics, rows = evaluate(model, loader, device)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        ckpt_path = Path(args.checkpoint)
        out_dir = ckpt_path.parent / f"eval_{args.split.lower()}_{cfg['data'].get('eval_num_clips', 1)}clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8")
    save_json(out_dir / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
