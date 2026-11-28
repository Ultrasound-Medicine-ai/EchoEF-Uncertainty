from __future__ import annotations

import math

import torch
from torch import nn


class PhaseAwareVolumeExtrema(nn.Module):
    """Differentiable phase-aware soft extrema for an echo-derived evidence curve.

    The input curve is a learned 2D echo-derived volume-evidence trajectory, not a
    supervised per-frame 3D LV volume curve. The soft extrema read EDV/ESV-like
    calibrated endpoints from this trajectory with help from ED/ES phase logits
    and an optional ED/ES phase prior.
    """

    def __init__(self, tau: float = 0.2, lambda_phase: float = 1.0, lambda_prior: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.tau = nn.Parameter(torch.tensor(float(tau)))
        self.lambda_phase = nn.Parameter(torch.tensor(float(lambda_phase)))
        self.lambda_prior = nn.Parameter(torch.tensor(float(lambda_prior)))
        self.eps = eps

    def forward(
        self,
        mu_v: torch.Tensor,
        ed_logits: torch.Tensor,
        es_logits: torch.Tensor,
        phase_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pi_ed = torch.softmax(ed_logits, dim=1)
        pi_es = torch.softmax(es_logits, dim=1)
        mu_norm = (mu_v - mu_v.mean(dim=1, keepdim=True)) / (mu_v.std(dim=1, keepdim=True) + self.eps)
        tau = self.tau.abs().clamp_min(0.01)
        score_ed = mu_norm / tau + self.lambda_phase * torch.log(pi_ed.clamp_min(self.eps))
        score_es = -mu_norm / tau + self.lambda_phase * torch.log(pi_es.clamp_min(self.eps))

        if phase_seq is not None:
            # ED prior peaks at phase 0/1, ES prior peaks at phase 0.5.
            phase = phase_seq.to(mu_v.device, dtype=mu_v.dtype).clamp(0.0, 1.0)
            ed_prior = torch.cos(2 * math.pi * phase)  # max at 0 and 1
            es_prior = -torch.cos(2 * math.pi * phase) # max at 0.5
            score_ed = score_ed + self.lambda_prior * ed_prior
            score_es = score_es + self.lambda_prior * es_prior

        w_ed = torch.softmax(score_ed, dim=1)
        w_es = torch.softmax(score_es, dim=1)
        curve_edv = (w_ed * mu_v).sum(dim=1)
        curve_esv = (w_es * mu_v).sum(dim=1)
        return {
            "aux_traj_edv": curve_edv,
            "aux_traj_esv": curve_esv,
            "curve_edv": curve_edv,
            "curve_esv": curve_esv,
            "curve_sv": (curve_edv - curve_esv).clamp_min(self.eps),
            "curve_ef": 100.0 * (curve_edv - curve_esv).clamp_min(self.eps) / curve_edv.clamp_min(self.eps),
            "ed_weights": w_ed,
            "es_weights": w_es,
            "ed_weight_entropy": -(w_ed * torch.log(w_ed.clamp_min(self.eps))).sum(dim=1),
            "es_weight_entropy": -(w_es * torch.log(w_es.clamp_min(self.eps))).sum(dim=1),
        }
