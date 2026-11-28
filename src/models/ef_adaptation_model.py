from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.r2plus1d_backbone import RiskFormerBackbone


class EFAdaptationModel(nn.Module):
    """Stage-1 cardiac-function adaptation model.

    This model is intentionally simple: it adapts the R2Plus1D backbone to EF/clinical-boundary
    signals and then Stage 2 loads only `backbone.*` weights.
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.seq_len = int(cfg.get("seq_len", 32))
        self.max_seq_len = int(cfg.get("max_seq_len", 64))
        token_dim = int(cfg.get("token_dim", 256))
        self.backbone = RiskFormerBackbone(
            pretrained=bool(cfg.get("use_pretrained_r2plus1d", True)),
            freeze_backbone=bool(cfg.get("freeze_backbone", False)),
            use_conv_adapter=bool(cfg.get("use_conv_adapter", True)),
            adapter_bottleneck=int(cfg.get("adapter_bottleneck", 32)),
        )
        self.token_proj = nn.Linear(256, token_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_seq_len, token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=int(cfg.get("transformer_heads", 4)),
            dim_feedforward=token_dim * 4,
            dropout=float(cfg.get("dropout", 0.1)),
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(cfg.get("transformer_layers", 2)))
        self.pool = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim), nn.GELU())

        self.ef_head = nn.Linear(token_dim, 1)
        # logits for P(EF < 40) and P(EF < 50)
        self.ordinal_head = nn.Linear(token_dim, 2)
        self.bucket_head = nn.Linear(token_dim, 3)
        self.ed_head = nn.Linear(token_dim, 1)
        self.es_head = nn.Linear(token_dim, 1)
        self.prototypes = nn.Parameter(torch.randn(3, token_dim) * 0.02)

    def forward(self, video: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(video)                         # B,C,T,H,W
        x = feat.mean(dim=(-1, -2)).transpose(1, 2)         # B,T,C
        x = F.interpolate(x.transpose(1, 2), size=self.seq_len, mode="linear", align_corners=False).transpose(1, 2)
        tokens = self.token_proj(x)
        h = self.encoder(tokens + self.pos_embed[:, : self.seq_len])
        pooled = self.pool(h.mean(dim=1))
        raw_ef = self.ef_head(pooled).squeeze(-1)
        pred_ef = 100.0 * torch.sigmoid(raw_ef)
        proto_logits = -torch.cdist(F.normalize(pooled, dim=-1), F.normalize(self.prototypes, dim=-1))
        return {
            "tokens": tokens,
            "h_t": h,
            "embedding": pooled,
            "raw_ef": raw_ef,
            "pred_ef": pred_ef,
            "ordinal_logits": self.ordinal_head(pooled),
            "ef_bucket_logits": self.bucket_head(pooled),
            "prototype_logits": proto_logits,
            "ed_logits": self.ed_head(h).squeeze(-1),
            "es_logits": self.es_head(h).squeeze(-1),
        }
