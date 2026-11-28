from __future__ import annotations

import torch
from torch import nn


class ConvResidualAdapter3D(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 32, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.adapter = nn.Sequential(
                nn.Conv3d(channels, bottleneck, kernel_size=1),
                nn.GELU(),
                nn.Conv3d(bottleneck, channels, kernel_size=1),
            )
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, x: torch.Tensor, bucket_probs: torch.Tensor | None = None) -> torch.Tensor:
        if not self.enabled:
            return x
        return x + self.adapter(x)


class BucketConditionalAdapter(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 32, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.adapters = nn.ModuleList([ConvResidualAdapter3D(channels, bottleneck, True) for _ in range(3)])

    def forward(self, x: torch.Tensor, bucket_probs: torch.Tensor | None = None) -> torch.Tensor:
        if not self.enabled or bucket_probs is None:
            return x
        adapted = torch.stack([adapter(x) for adapter in self.adapters], dim=1)
        weights = bucket_probs.view(bucket_probs.shape[0], 3, 1, 1, 1, 1)
        return (adapted * weights).sum(dim=1)
