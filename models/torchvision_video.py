"""Additional Torchvision official Kinetics-400 video architectures (R(2+1)D-18, Swin3D-T)."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision.models.video import (
    R2Plus1D_18_Weights,
    Swin3D_T_Weights,
    r2plus1d_18,
    swin3d_t,
)

from core.exceptions import ModelError
from models.base import BaseVideoModel
from models.factory import ModelFactory


@ModelFactory.register("r2plus1d_18")
class R2Plus1D18BehaviorModel(BaseVideoModel):
    """Factorized 2D+1D ResNet-18 with official Kinetics-400 transfer learning weights."""

    architecture_name: str = "r2plus1d_18"

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.2,
        model_version: str = "2.0.0",
    ) -> None:
        super().__init__(num_classes=num_classes, model_version=model_version)
        if not (0.0 <= dropout < 1.0):
            raise ModelError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        self.dropout = float(dropout)
        weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
        self.backbone = r2plus1d_18(weights=weights)
        in_features = int(self.backbone.fc.in_features)
        self.backbone.fc = (
            nn.Sequential(nn.Dropout(p=self.dropout), nn.Linear(in_features, num_classes))
            if self.dropout > 0.0
            else nn.Linear(in_features, num_classes)
        )

    def _layer_group_map(self) -> dict[str, nn.Module]:
        return {
            "stem": self.backbone.stem,
            "layer1": self.backbone.layer1,
            "layer2": self.backbone.layer2,
            "layer3": self.backbone.layer3,
            "layer4": self.backbone.layer4,
            "fc": self.backbone.fc,
        }

    def available_layer_groups(self) -> list[str]:
        return ["stem", "layer1", "layer2", "layer3", "layer4", "fc"]

    def freeze_backbone(self) -> None:
        for name, module in self._layer_group_map().items():
            req = name == "fc"
            for param in module.parameters():
                param.requires_grad = req

    def unfreeze_backbone(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def unfreeze_layers(self, layer_names: Sequence[str]) -> list[str]:
        groups = self._layer_group_map()
        unknown = [n for n in layer_names if n not in groups]
        if unknown:
            raise ModelError(f"Unknown R(2+1)D-18 layer group(s): {unknown}. Available: {list(groups.keys())}")
        targets = list(dict.fromkeys([*layer_names, "fc"]))
        for name in targets:
            for param in groups[name].parameters():
                param.requires_grad = True
        return targets

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ModelError(f"R2Plus1D18BehaviorModel expects 5D [B, C, T, H, W], got {tuple(x.shape)}.")
        return self.backbone(x)

    def get_model_kwargs(self) -> dict[str, Any]:
        return {"dropout": self.dropout}


@ModelFactory.register("swin3d_t")
class Swin3DTBehaviorModel(BaseVideoModel):
    """Video Swin Transformer Tiny with official Torchvision Kinetics-400 weights."""

    architecture_name: str = "swin3d_t"

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.2,
        model_version: str = "2.0.0",
    ) -> None:
        super().__init__(num_classes=num_classes, model_version=model_version)
        if not (0.0 <= dropout < 1.0):
            raise ModelError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        self.dropout = float(dropout)
        weights = Swin3D_T_Weights.KINETICS400_V1 if pretrained else None
        self.backbone = swin3d_t(weights=weights)
        in_features = int(self.backbone.head.in_features)
        self.backbone.head = (
            nn.Sequential(nn.Dropout(p=self.dropout), nn.Linear(in_features, num_classes))
            if self.dropout > 0.0
            else nn.Linear(in_features, num_classes)
        )

    def _layer_group_map(self) -> dict[str, nn.Module]:
        return {
            "patch_embed": self.backbone.patch_embed,
            "stage1": self.backbone.features[0],
            "stage2": self.backbone.features[1:3],
            "stage3": self.backbone.features[3:5],
            "stage4": self.backbone.features[5:],
            "fc": self.backbone.head,
        }

    def available_layer_groups(self) -> list[str]:
        return ["patch_embed", "stage1", "stage2", "stage3", "stage4", "fc"]

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.head.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def unfreeze_layers(self, layer_names: Sequence[str]) -> list[str]:
        groups = self._layer_group_map()
        unknown = [n for n in layer_names if n not in groups]
        if unknown:
            raise ModelError(f"Unknown Swin3D-T layer group(s): {unknown}. Available: {list(groups.keys())}")
        targets = list(dict.fromkeys([*layer_names, "fc"]))
        for name in targets:
            for param in groups[name].parameters():
                param.requires_grad = True
        return targets

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ModelError(f"Swin3DTBehaviorModel expects 5D [B, C, T, H, W], got {tuple(x.shape)}.")
        return self.backbone(x)

    def get_model_kwargs(self) -> dict[str, Any]:
        return {"dropout": self.dropout}
