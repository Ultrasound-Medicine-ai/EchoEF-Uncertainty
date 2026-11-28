from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.models.lora_layers import LoRALinear
from src.models.soft_extrema import PhaseAwareVolumeExtrema


def phase_fourier_features(phase_seq: torch.Tensor) -> torch.Tensor:
    """Fourier features for normalized cardiac phase.

    phase=0 and phase=1 are both ED-like, so periodic sin/cos features are more
    appropriate than frame-index sinusoidal position encodings.
    """
    phase = phase_seq.clamp(0.0, 1.0)
    return torch.stack(
        [
            torch.sin(2 * math.pi * phase),
            torch.cos(2 * math.pi * phase),
            torch.sin(4 * math.pi * phase),
            torch.cos(4 * math.pi * phase),
        ],
        dim=-1,
    )


def cyclic_phase_distance_matrix(phase_seq: torch.Tensor) -> torch.Tensor:
    """Pairwise cyclic distance d(phi_i, phi_j) in [0, 0.5]."""
    diff = (phase_seq[:, :, None] - phase_seq[:, None, :]).abs()
    return torch.minimum(diff, 1.0 - diff).clamp_min(0.0)


class PhaseConditionedTransformerLayer(nn.Module):
    """Transformer encoder layer with cardiac phase-conditioned attention.

    The main TIM variant should use `phase_attention_mode='bias'`, which adds a
    cyclic phase-distance bias to attention logits:
        score_ij = q_i k_j / sqrt(d) - beta * d_cyc(phi_i, phi_j)^2

    This modulates "who attends to whom" without contaminating the value vectors.
    Optional q/k injection is retained for ablation.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.1,
        use_lora: bool = False,
        lora_rank: int = 8,
        phase_attention_mode: str = "bias",  # none | input | qk | bias | qk_bias
        phase_bias_init: float = 2.0,
        phase_qk_gate_init: float = 0.05,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"token_dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.phase_attention_mode = str(phase_attention_mode).lower()

        self.q_proj = LoRALinear(dim, dim, lora_rank, enabled=use_lora)
        self.k_proj = LoRALinear(dim, dim, lora_rank, enabled=use_lora)
        self.v_proj = LoRALinear(dim, dim, lora_rank, enabled=use_lora)
        self.out_proj = LoRALinear(dim, dim, lora_rank, enabled=use_lora)

        self.phase_proj_q = nn.Linear(4, dim) if self.phase_attention_mode in {"qk", "qk_bias"} else None
        self.phase_proj_k = nn.Linear(4, dim) if self.phase_attention_mode in {"qk", "qk_bias"} else None
        # small gates prevent the phase projection from dominating early training
        self.phase_q_gate = nn.Parameter(torch.tensor(float(phase_qk_gate_init)))
        self.phase_k_gate = nn.Parameter(torch.tensor(float(phase_qk_gate_init)))
        # softplus(beta_raw) gives a positive cyclic-distance penalty
        self.phase_bias_raw = nn.Parameter(torch.tensor(math.log(math.exp(float(phase_bias_init)) - 1.0)))

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            LoRALinear(dim, dim * 4, lora_rank, enabled=use_lora),
            nn.GELU(),
            nn.Dropout(dropout),
            LoRALinear(dim * 4, dim, lora_rank, enabled=use_lora),
        )

    def _reshape_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, phase_seq: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = x
        x_norm = self.norm1(x)
        q = self.q_proj(x_norm)
        k = self.k_proj(x_norm)
        v = self.v_proj(x_norm)

        phase_feats = None
        if phase_seq is not None:
            phase_feats = phase_fourier_features(phase_seq)

        if phase_feats is not None and self.phase_attention_mode in {"qk", "qk_bias"}:
            q = q + self.phase_q_gate * self.phase_proj_q(phase_feats)
            k = k + self.phase_k_gate * self.phase_proj_k(phase_feats)

        qh = self._reshape_heads(q)
        kh = self._reshape_heads(k)
        vh = self._reshape_heads(v)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale

        if phase_seq is not None and self.phase_attention_mode in {"bias", "qk_bias"}:
            d = cyclic_phase_distance_matrix(phase_seq).to(scores.dtype)
            beta = F.softplus(self.phase_bias_raw).to(scores.dtype)
            scores = scores - beta * (d[:, None] ** 2)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        ctx = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(x.shape)
        x = residual + self.dropout(self.out_proj(ctx))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        # return mean attention over heads for optional visualization/debug
        return x, attn.mean(dim=1).detach()


class PhaseConditionedTransformerEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        use_lora: bool,
        lora_rank: int,
        phase_attention_mode: str,
        phase_bias_init: float,
        phase_qk_gate_init: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                PhaseConditionedTransformerLayer(
                    dim=dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_lora=use_lora,
                    lora_rank=lora_rank,
                    phase_attention_mode=phase_attention_mode,
                    phase_bias_init=phase_bias_init,
                    phase_qk_gate_init=phase_qk_gate_init,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, phase_seq: torch.Tensor | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attns: list[torch.Tensor] = []
        for layer in self.layers:
            x, attn = layer(x, phase_seq=phase_seq)
            if attn is not None:
                attns.append(attn)
        return self.norm(x), attns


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
        use_phase_encoding: bool = False,
        phase_attention_mode: str = "bias",  # none | input | qk | bias | qk_bias
        phase_bias_init: float = 2.0,
        phase_qk_gate_init: float = 0.05,
        decoder_type: str = "pooled",  # pooled | curve | hybrid
        soft_extrema_tau: float = 0.2,
        soft_extrema_lambda_phase: float = 1.0,
        soft_extrema_lambda_prior: float = 0.5,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.max_seq_len = max_seq_len
        self.eps = eps
        self.decoder_type = decoder_type.lower()
        self.use_phase_encoding = bool(use_phase_encoding)
        self.phase_attention_mode = str(phase_attention_mode).lower()

        self.token_proj = LoRALinear(in_channels, token_dim, lora_rank, enabled=use_lora)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, token_dim))
        self.phase_input_proj = nn.Linear(4, token_dim) if self.use_phase_encoding or self.phase_attention_mode == "input" else None
        self.encoder = PhaseConditionedTransformerEncoder(
            dim=token_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            use_lora=use_lora,
            lora_rank=lora_rank,
            phase_attention_mode=self.phase_attention_mode,
            phase_bias_init=phase_bias_init,
            phase_qk_gate_init=phase_qk_gate_init,
        )
        self.mu_head = nn.Linear(token_dim, 1)
        self.ed_head = nn.Linear(token_dim, 1)
        self.es_head = nn.Linear(token_dim, 1)
        self.pool = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim), nn.GELU())
        self.raw_esv_head = nn.Linear(token_dim, 1)
        self.raw_sv_head = nn.Linear(token_dim, 1)
        self.bucket_head = nn.Linear(token_dim, 3)
        self.sigma_head = nn.Linear(token_dim, 3)
        self.aux_ef_head = nn.Linear(token_dim, 1)
        self.volume_scale_log = nn.Parameter(torch.tensor(math.log(80.0)))
        self.hybrid_logit = nn.Parameter(torch.tensor(0.0))
        self.extrema = PhaseAwareVolumeExtrema(
            tau=soft_extrema_tau,
            lambda_phase=soft_extrema_lambda_phase,
            lambda_prior=soft_extrema_lambda_prior,
        )

    def forward(self, feat_mid: torch.Tensor, phase_seq: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x = feat_mid.mean(dim=(-1, -2)).transpose(1, 2)
        x = F.interpolate(x.transpose(1, 2), size=self.seq_len, mode="linear", align_corners=False).transpose(1, 2)
        tokens = self.token_proj(x)
        if phase_seq is not None:
            phase_seq = F.interpolate(phase_seq[:, None].float(), size=self.seq_len, mode="linear", align_corners=False).squeeze(1)
        if phase_seq is not None and self.phase_input_proj is not None and (self.use_phase_encoding or self.phase_attention_mode == "input"):
            tokens = tokens + self.phase_input_proj(phase_fourier_features(phase_seq))
        h, attns = self.encoder(tokens + self.pos_embed[:, : self.seq_len], phase_seq=phase_seq)
        pooled = self.pool(h.mean(dim=1))

        # Learned 2D echo-derived volume-evidence trajectory, calibrated by EDV/ESV losses.
        mu_raw = self.mu_head(h).squeeze(-1)
        mu_v = F.softplus(mu_raw) * self.volume_scale_log.exp().clamp(1.0, 300.0) + self.eps
        ed_logits = self.ed_head(h).squeeze(-1)
        es_logits = self.es_head(h).squeeze(-1)
        curve_out = self.extrema(mu_v, ed_logits, es_logits, phase_seq=phase_seq)

        pooled_esv = F.softplus(self.raw_esv_head(pooled)).squeeze(-1) + self.eps
        pooled_sv = F.softplus(self.raw_sv_head(pooled)).squeeze(-1) + self.eps
        pooled_edv = pooled_esv + pooled_sv
        pooled_ef = 100.0 * pooled_sv / pooled_edv.clamp_min(self.eps)

        curve_edv = curve_out["curve_edv"].clamp_min(self.eps)
        curve_esv = curve_out["curve_esv"].clamp_min(self.eps)
        curve_sv = (curve_edv - curve_esv).clamp_min(self.eps)
        curve_ef = 100.0 * curve_sv / curve_edv.clamp_min(self.eps)

        if self.decoder_type == "curve":
            pred_edv, pred_esv, pred_sv, pred_ef = curve_edv, curve_esv, curve_sv, curve_ef
        elif self.decoder_type == "hybrid":
            alpha = torch.sigmoid(self.hybrid_logit)
            pred_edv = alpha * curve_edv + (1 - alpha) * pooled_edv
            pred_esv = alpha * curve_esv + (1 - alpha) * pooled_esv
            pred_sv = (pred_edv - pred_esv).clamp_min(self.eps)
            pred_ef = 100.0 * pred_sv / pred_edv.clamp_min(self.eps)
        else:
            pred_edv, pred_esv, pred_sv, pred_ef = pooled_edv, pooled_esv, pooled_sv, pooled_ef

        sigma = F.softplus(self.sigma_head(pooled)) + self.eps
        out = {
            "tokens": tokens,
            "h_t": h,
            "mu_v": mu_v,
            "volume_curve": mu_v,
            "ed_logits": ed_logits,
            "es_logits": es_logits,
            "ef_bucket_logits": self.bucket_head(pooled),
            "sigma_edv": sigma[:, 0],
            "sigma_esv": sigma[:, 1],
            "sigma_ef": sigma[:, 2],
            "pred_edv": pred_edv,
            "pred_esv": pred_esv,
            "pred_sv": pred_sv,
            "pred_ef": pred_ef.clamp(0.0, 100.0),
            "aux_pred_ef": self.aux_ef_head(pooled).squeeze(-1),
            "pooled_edv": pooled_edv,
            "pooled_esv": pooled_esv,
            "pooled_ef": pooled_ef,
            "curve_edv": curve_edv,
            "curve_esv": curve_esv,
            "curve_ef": curve_ef.clamp(0.0, 100.0),
            "hybrid_alpha": torch.sigmoid(self.hybrid_logit).expand_as(pred_ef),
        }
        if attns:
            out["phase_attention_map"] = attns[-1]
        out.update(curve_out)
        return out
