from __future__ import annotations

import torch
from torch import nn

from src.models.r2plus1d_backbone import RiskFormerBackbone
from src.models.transformer_measurement_head42 import EchoMeasurementTransformer


class EchoHFRiskModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.backbone = RiskFormerBackbone(
            pretrained=bool(cfg.get("use_pretrained_r2plus1d", False)),
            freeze_backbone=bool(cfg.get("freeze_backbone", True)),
            use_conv_adapter=bool(cfg.get("use_conv_adapter", True)),
            pretrained_backbone_path=cfg.get("pretrained_backbone_path"),
        )
        self.measurement = EchoMeasurementTransformer(
            in_channels=256,
            token_dim=int(cfg.get("token_dim", 256)),
            seq_len=int(cfg.get("seq_len", 32)),
            max_seq_len=int(cfg.get("max_seq_len", 64)),
            num_layers=int(cfg.get("transformer_layers", 2)),
            num_heads=int(cfg.get("transformer_heads", 4)),
            use_lora=bool(cfg.get("use_lora", True)),
            lora_rank=int(cfg.get("lora_rank", 8)),
        )

    def forward(self, video: torch.Tensor) -> dict[str, torch.Tensor]:
        feat_mid = self.backbone(video)
        out = self.measurement(feat_mid)
        out["feat_mid_shape"] = torch.tensor(feat_mid.shape, device=video.device)
        return out