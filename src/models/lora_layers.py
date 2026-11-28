from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Linear layer with optional LoRA residual branch.

    Output:
        y = Linear(x) + scale * B(A(dropout(x)))

    Notes:
        - base Linear remains trainable by default.
        - this is suitable for newly initialized Transformer heads.
        - if you later load a pretrained Transformer head, you may freeze base.weight/base.bias manually.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: float | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        enabled: bool = True,
    ):
        super().__init__()

        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.enabled = bool(enabled and r and r > 0)
        self.r = int(r) if r is not None else 0

        if self.enabled:
            self.lora_a = nn.Linear(in_features, self.r, bias=False)
            self.lora_b = nn.Linear(self.r, out_features, bias=False)
            self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

            alpha = float(lora_alpha) if lora_alpha is not None else float(self.r)
            self.scaling = alpha / float(self.r)

            nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_b.weight)
        else:
            self.lora_a = None
            self.lora_b = None
            self.dropout = nn.Identity()
            self.scaling = 0.0

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.enabled:
            y = y + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling
        return y
