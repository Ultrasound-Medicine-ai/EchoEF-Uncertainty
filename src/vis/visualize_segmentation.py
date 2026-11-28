from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch


def save_segmentation_overlay(image: torch.Tensor, gt_mask: torch.Tensor, pred_logits: torch.Tensor, output: str | Path, title: str = "") -> None:
    img = image.squeeze().detach().float().numpy()
    gt = gt_mask.squeeze().detach().float().numpy() > 0.5
    pred = torch.sigmoid(pred_logits).squeeze().detach().float().numpy() > 0.5
    plt.figure(figsize=(4, 4))
    plt.imshow(img, cmap="gray")
    plt.contour(gt, colors="lime", linewidths=1)
    plt.contour(pred, colors="red", linewidths=1)
    plt.title(title)
    plt.axis("off")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(output, dpi=150); plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    df = pd.read_csv(args.predictions)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    if {"dice_ed", "dice_es"}.issubset(df.columns):
        plt.figure(figsize=(4, 3)); plt.bar(["ED", "ES"], [df["dice_ed"].mean(), df["dice_es"].mean()]); plt.ylabel("Dice"); plt.tight_layout(); plt.savefig(out / "dice_summary.png", dpi=150); plt.close()
        print(f"generated 1 files in {out}")
    else:
        print(f"generated 0 files in {out}")


if __name__ == "__main__":
    main()
