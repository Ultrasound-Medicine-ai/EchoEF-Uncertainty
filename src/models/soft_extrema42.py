from __future__ import annotations

import torch
from torch import nn


class PhaseAwareVolumeExtrema(nn.Module):
    def __init__(self, tau: float = 0.2, lambda_phase: float = 1.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.tau = nn.Parameter(torch.tensor(float(tau)))
        self.lambda_phase = nn.Parameter(torch.tensor(float(lambda_phase)))
        self.eps = eps

    def forward(self, mu_v: torch.Tensor, ed_logits: torch.Tensor, es_logits: torch.Tensor) -> dict[str, torch.Tensor]:
        pi_ed = torch.softmax(ed_logits, dim=1)
        pi_es = torch.softmax(es_logits, dim=1)
        mu_norm = (mu_v - mu_v.mean(dim=1, keepdim=True)) / (mu_v.std(dim=1, keepdim=True) + self.eps)
        tau = self.tau.abs().clamp_min(0.01)
        score_ed = mu_norm / tau + self.lambda_phase * torch.log(pi_ed.clamp_min(self.eps))
        score_es = -mu_norm / tau + self.lambda_phase * torch.log(pi_es.clamp_min(self.eps))
        w_ed = torch.softmax(score_ed, dim=1)
        w_es = torch.softmax(score_es, dim=1)
        return {
            "aux_traj_edv": (w_ed * mu_v).sum(dim=1),
            "aux_traj_esv": (w_es * mu_v).sum(dim=1),
            "ed_weights": w_ed,
            "es_weights": w_es,
        }
