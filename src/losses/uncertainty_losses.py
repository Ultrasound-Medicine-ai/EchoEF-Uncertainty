from __future__ import annotations

import torch


class HeteroscedasticGaussianNLL(torch.nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        sigma = sigma.clamp_min(self.eps)
        log_var = 2.0 * torch.log(sigma)
        return (0.5 * torch.exp(-log_var) * (target - pred).pow(2) + 0.5 * log_var).mean()


class UncertaintyLoss(HeteroscedasticGaussianNLL):
    pass
