from __future__ import annotations

import torch
from torch import nn


class QualityHead(nn.Module):
    def __init__(self, in_channels: int = 3, num_levels: int = 3, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, hidden_dim, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.score = nn.Linear(hidden_dim, 1)
        self.level = nn.Linear(hidden_dim, num_levels)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim == 5:
            x = x.mean(dim=2)
        feat = self.encoder(x)
        return {"quality_score": self.score(feat).squeeze(1), "quality_level_logits": self.level(feat)}
