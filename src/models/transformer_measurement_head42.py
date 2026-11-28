from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.lora_layers import LoRALinear
from src.models.soft_extrema42 import PhaseAwareVolumeExtrema


class EchoMeasurementTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int = 256,
        token_dim: int = 256,
        seq_len: int = 32,
        max_seq_len: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_lora: bool = True,
        lora_rank: int = 8,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.max_seq_len = max_seq_len
        self.eps = eps
        self.token_proj = LoRALinear(in_channels, token_dim, lora_rank, enabled=use_lora)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, token_dim))
        layer = nn.TransformerEncoderLayer(token_dim, num_heads, dim_feedforward=token_dim * 4, dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.mu_head = nn.Linear(token_dim, 1)
        self.ed_head = nn.Linear(token_dim, 1)
        self.es_head = nn.Linear(token_dim, 1)
        self.pool = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim), nn.GELU())
        self.raw_esv_head = nn.Linear(token_dim, 1)
        self.raw_sv_head = nn.Linear(token_dim, 1)
        self.bucket_head = nn.Linear(token_dim, 3)
        self.sigma_head = nn.Linear(token_dim, 3)
        self.aux_ef_head = nn.Linear(token_dim, 1)
        self.extrema = PhaseAwareVolumeExtrema()

    def forward(self, feat_mid: torch.Tensor) -> dict[str, torch.Tensor]:
        x = feat_mid.mean(dim=(-1, -2)).transpose(1, 2)
        x = F.interpolate(x.transpose(1, 2), size=self.seq_len, mode="linear", align_corners=False).transpose(1, 2)
        tokens = self.token_proj(x)
        h = self.encoder(tokens + self.pos_embed[:, : self.seq_len])
        pooled = self.pool(h.mean(dim=1))
        mu_v = self.mu_head(h).squeeze(-1)
        ed_logits = self.ed_head(h).squeeze(-1)
        es_logits = self.es_head(h).squeeze(-1)
        pred_esv = F.softplus(self.raw_esv_head(pooled)).squeeze(-1) + self.eps
        pred_sv = F.softplus(self.raw_sv_head(pooled)).squeeze(-1) + self.eps
        pred_edv = pred_esv + pred_sv
        pred_ef = 100.0 * pred_sv / pred_edv.clamp_min(self.eps)
        sigma = F.softplus(self.sigma_head(pooled)) + self.eps
        out = {
            "tokens": tokens,
            "h_t": h,
            "mu_v": mu_v,
            "ed_logits": ed_logits,
            "es_logits": es_logits,
            "ef_bucket_logits": self.bucket_head(pooled),
            "sigma_edv": sigma[:, 0],
            "sigma_esv": sigma[:, 1],
            "sigma_ef": sigma[:, 2],
            "pred_edv": pred_edv,
            "pred_esv": pred_esv,
            "pred_sv": pred_sv,
            "pred_ef": pred_ef,
            "aux_pred_ef": self.aux_ef_head(pooled).squeeze(-1),
        }
        out.update(self.extrema(mu_v, ed_logits, es_logits))
        return out
