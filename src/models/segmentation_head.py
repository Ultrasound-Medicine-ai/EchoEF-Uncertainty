from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class LightweightMaskDecoder2D(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, out_size: int = 112) -> None:
        super().__init__()
        self.out_size = out_size
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1), nn.BatchNorm2d(hidden_channels), nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1), nn.BatchNorm2d(hidden_channels), nn.GELU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return F.interpolate(y, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)


class KeyPhaseSegDecoder(nn.Module):
    def __init__(self, in_channels: int = 256, hidden_channels: int = 64, out_size: int = 112) -> None:
        super().__init__()
        self.decoder = LightweightMaskDecoder2D(in_channels, hidden_channels, out_size)

    def forward(self, feat_mid: torch.Tensor, w_ed: torch.Tensor, w_es: torch.Tensor) -> dict[str, torch.Tensor]:
        if w_ed.shape[-1] != feat_mid.shape[2]:
            w_ed = F.interpolate(w_ed[:, None], size=feat_mid.shape[2], mode="linear", align_corners=False).squeeze(1)
            w_es = F.interpolate(w_es[:, None], size=feat_mid.shape[2], mode="linear", align_corners=False).squeeze(1)
        f_ed = (feat_mid * w_ed[:, None, :, None, None]).sum(dim=2)
        f_es = (feat_mid * w_es[:, None, :, None, None]).sum(dim=2)
        return {"pred_mask_ed": self.decoder(f_ed), "pred_mask_es": self.decoder(f_es)}


class StaticImageSegModel(nn.Module):
    def __init__(self, in_channels: int = 1, hidden_channels: int = 32, out_size: int = 112) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1), nn.BatchNorm2d(hidden_channels), nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels * 2, 3, stride=2, padding=1), nn.BatchNorm2d(hidden_channels * 2), nn.GELU(),
            nn.Conv2d(hidden_channels * 2, hidden_channels * 2, 3, padding=1), nn.BatchNorm2d(hidden_channels * 2), nn.GELU(),
        )
        self.decoder = LightweightMaskDecoder2D(hidden_channels * 2, hidden_channels, out_size)

    def forward(self, image_ed: torch.Tensor, image_es: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"pred_mask_ed": self.decoder(self.encoder(image_ed)), "pred_mask_es": self.decoder(self.encoder(image_es))}
