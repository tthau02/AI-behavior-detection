"""R3D-18 3D ResNet implementation for Phase 1 video behavior detection."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision.models.video import R3D_18_Weights, r3d_18

from core.exceptions import ModelError
from models.base import BaseVideoModel
from models.factory import ModelFactory


@ModelFactory.register("r3d_18")
class R3D18BehaviorModel(BaseVideoModel):
    """3D ResNet-18 (Kinetics-400 transfer learning) with configurable head & layer fine-tuning."""

    architecture_name: str = "r3d_18"

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.2,
        model_version: str = "1.0.0",
    ) -> None:
        super().__init__(num_classes=num_classes, model_version=model_version)
        if not (0.0 <= dropout < 1.0):
            raise ModelError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.dropout = float(dropout)
        self.pretrained_on_init = bool(pretrained)

        weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
        self.backbone = r3d_18(weights=weights)

        in_features = int(self.backbone.fc.in_features)
        if self.dropout > 0.0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=self.dropout),
                nn.Linear(in_features, self.num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(in_features, self.num_classes)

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
            req_grad = name == "fc"
            for param in module.parameters():
                param.requires_grad = req_grad

    def unfreeze_backbone(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def unfreeze_layers(self, layer_names: Sequence[str]) -> list[str]:
        groups = self._layer_group_map()
        unknown = [name for name in layer_names if name not in groups]
        if unknown:
            raise ModelError(
                f"Unknown layer group(s) for R3D-18: {unknown}. "
                f"Available groups: {list(groups.keys())}"
            )
        unfrozen: list[str] = []
        # Ensure classification head always remains trainable alongside selected layers
        targets = list(dict.fromkeys([*layer_names, "fc"]))
        for name in targets:
            for param in groups[name].parameters():
                param.requires_grad = True
            unfrozen.append(name)
        return unfrozen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ModelError(
                f"R3D18BehaviorModel expects 5D tensor [B, C, T, H, W], got shape {tuple(x.shape)}."
            )
        return self.backbone(x)

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "dropout": self.dropout,
        }
