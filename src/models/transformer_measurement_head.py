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


def uniform_phase_proxy(batch_size: int, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Annotation-free phase proxy used when GT ED/ES phase is not provided.

    This avoids using EchoNet ED/ES annotations as model inputs during VAL/TEST.
    It is only a normalized temporal proxy over the sampled clip, not a true
    clinical phase label.
    """
    return torch.linspace(0.0, 1.0, seq_len, device=device, dtype=dtype).unsqueeze(0).repeat(batch_size, 1)


def _inv_softplus(x: float) -> float:
    x = max(float(x), 1e-6)
    return math.log(math.exp(x) - 1.0)


class PhaseConditionedTransformerLayer(nn.Module):
    """Transformer encoder layer with cardiac phase-conditioned attention.

    Main TIM variant:
        score_ij = q_i k_j / sqrt(d) - beta_h * d_cyc(phi_i, phi_j)^2

    beta_h can be learned per attention head, which upgrades the prior from a
    fixed hand-tuned hyperparameter to a data-adaptive physiological prior.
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
        phase_bias_learnable: bool = True,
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
        self.phase_bias_learnable = bool(phase_bias_learnable)

        self.q_proj = LoRALinear(dim, dim, lora_rank, enabled=use_lora)
        self.k_proj = LoRALinear(dim, dim, lora_rank, enabled=use_lora)
        self.v_proj = LoRALinear(dim, dim, lora_rank, enabled=use_lora)
        self.out_proj = LoRALinear(dim, dim, lora_rank, enabled=use_lora)

        self.phase_proj_q = nn.Linear(4, dim) if self.phase_attention_mode in {"qk", "qk_bias"} else None
        self.phase_proj_k = nn.Linear(4, dim) if self.phase_attention_mode in {"qk", "qk_bias"} else None
        self.phase_q_gate = nn.Parameter(torch.tensor(float(phase_qk_gate_init)))
        self.phase_k_gate = nn.Parameter(torch.tensor(float(phase_qk_gate_init)))

        if self.phase_bias_learnable:
            self.phase_bias_raw = nn.Parameter(torch.full((num_heads,), _inv_softplus(phase_bias_init)))
            self.register_buffer("phase_beta_fixed", torch.empty(0), persistent=False)
        else:
            self.register_parameter("phase_bias_raw", None)
            self.register_buffer("phase_beta_fixed", torch.full((num_heads,), float(phase_bias_init)))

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

    def _phase_beta(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if self.phase_bias_learnable:
            beta = F.softplus(self.phase_bias_raw)
        else:
            beta = self.phase_beta_fixed
        return beta.to(device=device, dtype=dtype).view(1, self.num_heads, 1, 1)

    def forward(
        self,
        x: torch.Tensor,
        phase_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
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

        beta = None
        if phase_seq is not None and self.phase_attention_mode in {"bias", "qk_bias"}:
            d = cyclic_phase_distance_matrix(phase_seq).to(scores.dtype)
            beta = self._phase_beta(scores.dtype, scores.device)
            scores = scores - beta * (d[:, None] ** 2)

        attn = torch.softmax(scores, dim=-1)
        attn_drop = self.dropout(attn)
        ctx = torch.matmul(attn_drop, vh).transpose(1, 2).contiguous().view(x.shape)
        x = residual + self.dropout(self.out_proj(ctx))
        x = x + self.dropout(self.ffn(self.norm2(x)))

        attn_mean = attn.mean(dim=1).detach()
        # attention entropy per sample: high means diffuse/uncertain temporal dependency
        attn_entropy = -(attn * torch.log(attn.clamp_min(1e-8))).sum(dim=-1).mean(dim=(1, 2))
        beta_mean = None if beta is None else beta.flatten().mean().expand(x.shape[0])
        return x, attn_mean, attn_entropy, beta_mean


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
        phase_bias_learnable: bool,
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
                    phase_bias_learnable=phase_bias_learnable,
                    phase_qk_gate_init=phase_qk_gate_init,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        phase_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        attns: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        betas: list[torch.Tensor] = []
        for layer in self.layers:
            x, attn, entropy, beta = layer(x, phase_seq=phase_seq)
            if attn is not None:
                attns.append(attn)
            if entropy is not None:
                entropies.append(entropy)
            if beta is not None:
                betas.append(beta)

        phase_attention_entropy = torch.stack(entropies, dim=0).mean(dim=0) if entropies else None
        phase_beta = torch.stack(betas, dim=0).mean(dim=0) if betas else None
        return self.norm(x), attns, phase_attention_entropy, phase_beta


class EchoMeasurementTransformer(nn.Module):
    """Structured EF/EDV/ESV measurement head.

    One-shot TIM-safe variant:
    - keeps the original pooled/curve/hybrid path as a robust fallback;
    - adds lightweight spatial attention before temporal modeling, initialized as
      uniform pooling so it starts close to the previous global-average head;
    - adds a self-localized ED/ES token branch supervised by ED/ES labels but not
      requiring ED/ES phase at inference;
    - uses phase-confidence gating to blend self-localized endpoints with the
      original curve branch instead of replacing it.
    """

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
        phase_bias_learnable: bool = True,
        phase_qk_gate_init: float = 0.05,
        decoder_type: str = "pooled",  # pooled | curve | hybrid
        use_hybrid_gate: bool = True,
        soft_extrema_tau: float = 0.2,
        soft_extrema_lambda_phase: float = 1.0,
        soft_extrema_lambda_prior: float = 0.5,
        spatial_pool_size: int = 2,
        enable_self_localization: bool = True,
        phase_selection_tau: float = 0.8,
        phase_local_window: int = 1,
        localization_gate_init_bias: float = -1.5,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.max_seq_len = max_seq_len
        self.eps = eps
        self.decoder_type = decoder_type.lower()
        self.use_hybrid_gate = bool(use_hybrid_gate)
        self.use_phase_encoding = bool(use_phase_encoding)
        self.phase_attention_mode = str(phase_attention_mode).lower()
        self.spatial_pool_size = max(1, int(spatial_pool_size))
        self.enable_self_localization = bool(enable_self_localization)
        # `phase_selection_tau` is the fixed inference temperature. During training
        # the trainer may update `current_phase_selection_tau` for annealing.
        # Keeping the two values separate makes checkpoints comparable at eval time.
        self.eval_phase_selection_tau = float(phase_selection_tau)
        self.current_phase_selection_tau = float(phase_selection_tau)
        self.phase_selection_tau = float(phase_selection_tau)  # backward-compatible alias
        self.phase_local_window = max(0, int(phase_local_window))

        # Lightweight spatial attention. Zero init makes the first forward pass
        # equivalent to uniform pooling over the coarse SxS grid, keeping the
        # previous model behavior as a stable starting point.
        self.spatial_score = nn.Linear(in_channels, 1)
        nn.init.zeros_(self.spatial_score.weight)
        nn.init.zeros_(self.spatial_score.bias)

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
            phase_bias_learnable=phase_bias_learnable,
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

        # Self-localized endpoint branch: ED token -> EDV, ES token -> ESV.
        self.self_edv_head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim // 2), nn.GELU(), nn.Linear(token_dim // 2, 1))
        self.self_esv_head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim // 2), nn.GELU(), nn.Linear(token_dim // 2, 1))
        self.localization_gate = nn.Sequential(
            nn.LayerNorm(token_dim + 4),
            nn.Linear(token_dim + 4, token_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim // 2, 2),
        )
        # Start by mostly trusting the old curve branch; let the new ED/ES branch
        # earn weight as phase confidence improves.
        nn.init.zeros_(self.localization_gate[-1].weight)
        nn.init.constant_(self.localization_gate[-1].bias, float(localization_gate_init_bias))

        # Static fallback for ablation; gated hybrid is the main version.
        self.hybrid_logit = nn.Parameter(torch.tensor(0.0))
        self.hybrid_gate = nn.Sequential(
            nn.LayerNorm(token_dim + 5),
            nn.Linear(token_dim + 5, token_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim // 2, 2),
        )

        self.extrema = PhaseAwareVolumeExtrema(
            tau=soft_extrema_tau,
            lambda_phase=soft_extrema_lambda_phase,
            lambda_prior=soft_extrema_lambda_prior,
        )

    def set_phase_selection_temperature(self, tau: float) -> None:
        self.current_phase_selection_tau = float(tau)
        self.phase_selection_tau = float(tau)  # keep old checkpoints/logging code compatible

    def get_phase_selection_temperature(self, temperature: float | None = None) -> float:
        if temperature is not None:
            return float(temperature)
        # Training uses the annealed/current temperature. Evaluation always uses
        # the fixed final temperature from config, usually 0.8.
        return float(self.current_phase_selection_tau if self.training else self.eval_phase_selection_tau)

    def _prepare_phase(self, batch_size: int, token_len: int, device: torch.device, dtype: torch.dtype, phase_seq: torch.Tensor | None) -> torch.Tensor | None:
        if self.phase_attention_mode == "none" and not self.use_phase_encoding:
            return None
        if phase_seq is None:
            return uniform_phase_proxy(batch_size, token_len, device=device, dtype=dtype)
        return F.interpolate(phase_seq[:, None].float(), size=token_len, mode="linear", align_corners=False).squeeze(1).to(device=device, dtype=dtype)

    def _frame_tokens_from_feat(self, feat_mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return [B,T,C] frame tokens plus spatial entropy [B]."""
        b, c, t, h, w = feat_mid.shape
        if self.spatial_pool_size <= 1:
            x = feat_mid.mean(dim=(-1, -2)).transpose(1, 2)
            entropy = torch.zeros(b, device=feat_mid.device, dtype=feat_mid.dtype)
            return x, entropy

        y = feat_mid.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        y = F.adaptive_avg_pool2d(y, (self.spatial_pool_size, self.spatial_pool_size))
        y = y.flatten(2).transpose(1, 2)  # [B*T, S*S, C]
        logits = self.spatial_score(y).squeeze(-1)
        w_sp = torch.softmax(logits, dim=1)
        x = (w_sp.unsqueeze(-1) * y).sum(dim=1).reshape(b, t, c)
        entropy = -(w_sp * torch.log(w_sp.clamp_min(1e-8))).sum(dim=1).reshape(b, t).mean(dim=1)
        return x, entropy

    def _phase_selection_weights(self, logits: torch.Tensor, temperature: float | None = None) -> torch.Tensor:
        tau = max(self.get_phase_selection_temperature(temperature), 0.2)
        w = torch.softmax(logits / tau, dim=1)
        if self.phase_local_window > 0 and w.shape[1] > 2:
            pad = int(self.phase_local_window)
            # Smoothing avoids brittle one-frame decisions while preserving a
            # peaked differentiable ED/ES selection.
            ww = F.pad(w.unsqueeze(1), (pad, pad), mode="replicate")
            ww = F.avg_pool1d(ww, kernel_size=2 * pad + 1, stride=1).squeeze(1)
            w = ww / ww.sum(dim=1, keepdim=True).clamp_min(self.eps)
        return w

    @staticmethod
    def _norm_entropy(weights: torch.Tensor) -> torch.Tensor:
        ent = -(weights * torch.log(weights.clamp_min(1e-8))).sum(dim=1)
        return ent / math.log(max(int(weights.shape[1]), 2))

    def forward(
        self,
        feat_mid: torch.Tensor,
        phase_seq: torch.Tensor | None = None,
        temperature: float | None = None,
    ) -> dict[str, torch.Tensor]:
        phase_selection_temperature = self.get_phase_selection_temperature(temperature)
        x, spatial_entropy = self._frame_tokens_from_feat(feat_mid)
        x = F.interpolate(x.transpose(1, 2), size=self.seq_len, mode="linear", align_corners=False).transpose(1, 2)
        tokens = self.token_proj(x)

        phase_used = self._prepare_phase(tokens.shape[0], self.seq_len, tokens.device, tokens.dtype, phase_seq)
        if phase_used is not None and self.phase_input_proj is not None and (self.use_phase_encoding or self.phase_attention_mode == "input"):
            tokens = tokens + self.phase_input_proj(phase_fourier_features(phase_used))

        h, attns, phase_attention_entropy, phase_beta = self.encoder(tokens + self.pos_embed[:, : self.seq_len], phase_seq=phase_used)
        pooled = self.pool(h.mean(dim=1))

        # Learned 2D echo-derived volume-evidence trajectory, calibrated by EDV/ESV losses.
        mu_raw = self.mu_head(h).squeeze(-1)
        mu_v = F.softplus(mu_raw) * self.volume_scale_log.exp().clamp(1.0, 300.0) + self.eps
        ed_logits = self.ed_head(h).squeeze(-1)
        es_logits = self.es_head(h).squeeze(-1)
        curve_out = self.extrema(mu_v, ed_logits, es_logits, phase_seq=phase_used)

        pooled_esv = F.softplus(self.raw_esv_head(pooled)).squeeze(-1) + self.eps
        pooled_sv = F.softplus(self.raw_sv_head(pooled)).squeeze(-1) + self.eps
        pooled_edv = pooled_esv + pooled_sv
        pooled_ef = 100.0 * pooled_sv / pooled_edv.clamp_min(self.eps)

        curve_edv = curve_out["curve_edv"].clamp_min(self.eps)
        curve_esv = curve_out["curve_esv"].clamp_min(self.eps)
        curve_sv = (curve_edv - curve_esv).clamp_min(self.eps)
        curve_ef = 100.0 * curve_sv / curve_edv.clamp_min(self.eps)

        # Self-localized ED/ES token branch. It is never the only path; the old
        # curve branch remains as a low-risk fallback.
        ed_select_weights = self._phase_selection_weights(ed_logits, phase_selection_temperature)
        es_select_weights = self._phase_selection_weights(es_logits, phase_selection_temperature)
        h_ed = torch.einsum("bt,btd->bd", ed_select_weights, h)
        h_es = torch.einsum("bt,btd->bd", es_select_weights, h)
        self_edv = F.softplus(self.self_edv_head(h_ed)).squeeze(-1) + self.eps
        self_esv = F.softplus(self.self_esv_head(h_es)).squeeze(-1) + self.eps
        self_sv = (self_edv - self_esv).clamp_min(self.eps)
        self_ef = 100.0 * self_sv / self_edv.clamp_min(self.eps)

        ed_entropy = self._norm_entropy(ed_select_weights)
        es_entropy = self._norm_entropy(es_select_weights)
        phase_confidence = (1.0 - 0.5 * (ed_entropy + es_entropy)).clamp(0.0, 1.0)
        self_curve_disagreement = torch.abs(self_ef - curve_ef)

        if self.enable_self_localization:
            loc_gate_in = torch.cat(
                [
                    pooled,
                    phase_confidence.unsqueeze(-1),
                    ed_entropy.unsqueeze(-1),
                    es_entropy.unsqueeze(-1),
                    self_curve_disagreement.unsqueeze(-1),
                ],
                dim=-1,
            )
            loc_gate = torch.sigmoid(self.localization_gate(loc_gate_in))
            loc_gate_edv = loc_gate[:, 0]
            loc_gate_esv = loc_gate[:, 1]
        else:
            loc_gate_edv = torch.zeros_like(curve_edv)
            loc_gate_esv = torch.zeros_like(curve_esv)

        evidence_edv = loc_gate_edv * self_edv + (1.0 - loc_gate_edv) * curve_edv
        evidence_esv = loc_gate_esv * self_esv + (1.0 - loc_gate_esv) * curve_esv
        evidence_sv = (evidence_edv - evidence_esv).clamp_min(self.eps)
        evidence_ef = 100.0 * evidence_sv / evidence_edv.clamp_min(self.eps)

        branch_disagreement = torch.abs(pooled_ef - evidence_ef)

        if self.decoder_type == "curve":
            pred_edv, pred_esv, pred_sv, pred_ef = evidence_edv, evidence_esv, evidence_sv, evidence_ef
            gate_edv = torch.zeros_like(pred_ef)
            gate_esv = torch.zeros_like(pred_ef)
        elif self.decoder_type == "hybrid":
            if self.use_hybrid_gate:
                gate_in = torch.cat(
                    [
                        pooled,
                        pooled_edv.unsqueeze(-1),
                        pooled_esv.unsqueeze(-1),
                        evidence_edv.unsqueeze(-1),
                        evidence_esv.unsqueeze(-1),
                        branch_disagreement.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                gate = torch.sigmoid(self.hybrid_gate(gate_in))
                # gate = weight of pooled branch. 1-gate = evidence branch.
                gate_edv = gate[:, 0]
                gate_esv = gate[:, 1]
            else:
                alpha = torch.sigmoid(self.hybrid_logit)
                gate_edv = (1.0 - alpha).expand_as(pooled_edv)
                gate_esv = (1.0 - alpha).expand_as(pooled_esv)

            pred_edv = gate_edv * pooled_edv + (1.0 - gate_edv) * evidence_edv
            pred_esv = gate_esv * pooled_esv + (1.0 - gate_esv) * evidence_esv
            pred_sv = (pred_edv - pred_esv).clamp_min(self.eps)
            pred_ef = 100.0 * pred_sv / pred_edv.clamp_min(self.eps)
        else:
            pred_edv, pred_esv, pred_sv, pred_ef = pooled_edv, pooled_esv, pooled_sv, pooled_ef
            gate_edv = torch.ones_like(pred_ef)
            gate_esv = torch.ones_like(pred_ef)

        sigma = F.softplus(self.sigma_head(pooled)) + self.eps
        zeros = torch.zeros_like(pred_ef)
        difficulty = (
            sigma[:, 2]
            + 0.05 * branch_disagreement.detach()
            + 0.05 * self_curve_disagreement.detach()
            + 2.0 * (1.0 - phase_confidence.detach())
        ).clamp_min(self.eps)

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
            "pooled_ef": pooled_ef.clamp(0.0, 100.0),
            "curve_edv": curve_edv,
            "curve_esv": curve_esv,
            "curve_ef": curve_ef.clamp(0.0, 100.0),
            "evidence_edv": evidence_edv,
            "evidence_esv": evidence_esv,
            "evidence_ef": evidence_ef.clamp(0.0, 100.0),
            "self_edv": self_edv,
            "self_esv": self_esv,
            "self_ef": self_ef.clamp(0.0, 100.0),
            "self_curve_disagreement": self_curve_disagreement,
            "localization_gate_edv": loc_gate_edv,
            "localization_gate_esv": loc_gate_esv,
            # backward-compatible scalar alpha plus new separate gates
            "hybrid_alpha": (1.0 - 0.5 * (gate_edv + gate_esv)).clamp(0.0, 1.0),
            "hybrid_gate_edv": gate_edv,
            "hybrid_gate_esv": gate_esv,
            "branch_disagreement": branch_disagreement,
            "phase_confidence": phase_confidence,
            "uncertainty_difficulty": difficulty,
            "phase_attention_entropy": phase_attention_entropy if phase_attention_entropy is not None else zeros,
            "phase_beta": phase_beta if phase_beta is not None else zeros,
            "spatial_entropy": spatial_entropy,
            "phase_selection_temperature": torch.full_like(pred_ef, float(phase_selection_temperature)),
        }
        if attns:
            out["phase_attention_map"] = attns[-1]
        out.update(curve_out)
        # expose the self-localized soft selection weights for visualization;
        # keep the existing ed_weights/es_weights from curve_out unchanged.
        out["ed_select_weights"] = ed_select_weights
        out["es_select_weights"] = es_select_weights
        return out
