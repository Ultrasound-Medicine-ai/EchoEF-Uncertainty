from __future__ import annotations

import torch
from torch import nn

from src.models.r2plus1d_backbone import RiskFormerBackbone
from src.models.transformer_measurement_head import EchoMeasurementTransformer


class EchoHFRiskModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()

        # Accept either full YAML cfg or model-only cfg.
        mcfg = cfg.get("model", cfg)
        dcfg = cfg.get("data", cfg)

        self.backbone = RiskFormerBackbone(
            pretrained=bool(mcfg.get("use_pretrained_r2plus1d", False)),
            freeze_backbone=bool(mcfg.get("freeze_backbone", True)),
            use_conv_adapter=bool(mcfg.get("use_conv_adapter", True)),
            pretrained_backbone_path=mcfg.get("pretrained_backbone_path"),
        )

        self.measurement = EchoMeasurementTransformer(
            in_channels=int(mcfg.get("in_channels", 256)),
            token_dim=int(mcfg.get("token_dim", 256)),
            seq_len=int(dcfg.get("seq_len", dcfg.get("num_frames", 64))),
            max_seq_len=int(dcfg.get("max_seq_len", dcfg.get("seq_len", 64))),
            num_layers=int(mcfg.get("transformer_layers", 1)),
            num_heads=int(mcfg.get("transformer_heads", 4)),
            dropout=float(mcfg.get("dropout", 0.1)),
            use_lora=bool(mcfg.get("use_lora", True)),
            lora_rank=int(mcfg.get("lora_rank", 8)),
            use_phase_encoding=bool(mcfg.get("use_phase_encoding", False)),
            phase_attention_mode=str(mcfg.get("phase_attention_mode", "bias")),
            phase_bias_init=float(mcfg.get("phase_bias_init", 2.0)),
            phase_bias_learnable=bool(mcfg.get("phase_bias_learnable", True)),
            phase_qk_gate_init=float(mcfg.get("phase_qk_gate_init", 0.05)),
            decoder_type=str(mcfg.get("decoder_type", "hybrid")),
            use_hybrid_gate=bool(mcfg.get("use_hybrid_gate", True)),
            soft_extrema_tau=float(mcfg.get("soft_extrema_tau", 0.2)),
            soft_extrema_lambda_phase=float(mcfg.get("soft_extrema_lambda_phase", 1.0)),
            soft_extrema_lambda_prior=float(mcfg.get("soft_extrema_lambda_prior", 0.5)),
            spatial_pool_size=int(mcfg.get("spatial_pool_size", 2)),
            enable_self_localization=bool(mcfg.get("enable_self_localization", True)),
            phase_selection_tau=float(mcfg.get("phase_selection_tau", 0.8)),
            phase_local_window=int(mcfg.get("phase_local_window", 1)),
            localization_gate_init_bias=float(mcfg.get("localization_gate_init_bias", -1.5)),
        )

    def set_phase_selection_temperature(self, tau: float) -> None:
        if hasattr(self.measurement, "set_phase_selection_temperature"):
            self.measurement.set_phase_selection_temperature(tau)

    def forward(
        self,
        video: torch.Tensor,
        phase_seq: torch.Tensor | None = None,
        temperature: float | None = None,
    ) -> dict[str, torch.Tensor]:
        feat_mid = self.backbone(video)
        out = self.measurement(feat_mid, phase_seq=phase_seq, temperature=temperature)
        out["feat_mid_shape"] = torch.tensor(feat_mid.shape, device=video.device)
        return out
