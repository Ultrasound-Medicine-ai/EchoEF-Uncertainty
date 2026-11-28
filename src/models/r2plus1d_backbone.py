from __future__ import annotations

import torch
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from src.models.adapters import ConvResidualAdapter3D


class RiskFormerBackbone(nn.Module):
    def __init__(
        self,
        pretrained: bool = False,
        freeze_backbone: bool = False,
        use_conv_adapter: bool = True,
        adapter_bottleneck: int = 32,
        pretrained_backbone_path: str | None = None,
    ) -> None:
        super().__init__()
        weights = R2Plus1D_18_Weights.DEFAULT if pretrained else None
        base = r2plus1d_18(weights=weights)

        # 加载自定义预训练权重
        if pretrained_backbone_path:
            self._load_legacy_r2plus1d_checkpoint(base, pretrained_backbone_path)

        self.stem = base.stem
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer3_adapter = ConvResidualAdapter3D(256, adapter_bottleneck, use_conv_adapter)
        if freeze_backbone:
            for module in [self.stem, self.layer1, self.layer2, self.layer3]:
                for p in module.parameters():
                    p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer3_adapter(x)

    def _load_legacy_r2plus1d_checkpoint(self, base, checkpoint_path: str) -> None:
        from pathlib import Path

        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Legacy R(2+1)D checkpoint not found: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif isinstance(ckpt, dict):
            state_dict = ckpt
        else:
            raise ValueError(f"Unsupported checkpoint type: {type(ckpt)}")

        base_state = base.state_dict()
        matched = {}

        for k, v in state_dict.items():
            clean_k = k
            if clean_k.startswith("module."):
                clean_k = clean_k[len("module."):]

            if clean_k in base_state and tuple(v.shape) == tuple(base_state[clean_k].shape):
                matched[clean_k] = v

        missing, unexpected = base.load_state_dict(matched, strict=False)

        print(
            f"[RiskFormerBackbone] loaded legacy R(2+1)D keys: "
            f"{len(matched)}/{len(base_state)} from {path}",
            flush=True,
        )