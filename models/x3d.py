"""X3D-M efficient 3D convolutional video architecture registered with ModelFactory."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from core.exceptions import ModelError
from models.base import BaseVideoModel
from models.factory import ModelFactory


def _round_width(width: int, multiplier: float, divisor: int = 8) -> int:
    raw = width * multiplier
    return max(divisor, int(raw + divisor / 2) // divisor * divisor)


class SqueezeExcitation3D(nn.Module):
    """3D channel attention block used inside X3D bottlenecks."""

    def __init__(self, channels: int, ratio: float = 0.0625) -> None:
        super().__init__()
        mid = _round_width(channels, ratio, divisor=8)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(channels, mid, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv3d(mid, channels, kernel_size=1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.gate(self.fc2(self.act(self.fc1(self.pool(x)))))
        return x * scale


class X3DBottleneck(nn.Module):
    """X3D inverted residual depthwise-separable 3D bottleneck with optional SE."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        inner_channels: int,
        spatial_stride: int = 1,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, inner_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(inner_channels)
        self.act1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv3d(
            inner_channels,
            inner_channels,
            kernel_size=(3, 3, 3),
            stride=(1, spatial_stride, spatial_stride),
            padding=(1, 1, 1),
            groups=inner_channels,
            bias=False,
        )
        self.bn2 = nn.BatchNorm3d(inner_channels)
        self.se = SqueezeExcitation3D(inner_channels) if use_se else nn.Identity()
        self.act2 = nn.SiLU(inplace=True)

        self.conv3 = nn.Conv3d(inner_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_channels)
        self.act_out = nn.ReLU(inplace=True)

        if spatial_stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(1, spatial_stride, spatial_stride),
                    bias=False,
                ),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act2(self.se(out))
        out = self.bn3(self.conv3(out))
        return self.act_out(out + identity)


@ModelFactory.register("x3d_m")
class X3DMBehaviorModel(BaseVideoModel):
    """X3D-M lightweight high-efficiency 3D CNN (Feichtenhofer, CVPR 2020).

    Designed for high throughput and low VRAM footprint on 8GB GPUs like RTX 3070.
    Runs 100% natively in PyTorch offline (pretrained=False), and supports loading
    official Kinetics-400 weights via torch.hub/pytorchvideo when pretrained=True.
    """

    architecture_name: str = "x3d_m"

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        dropout: float = 0.3,
        width_factor: float = 1.0,
        model_version: str = "2.0.0",
    ) -> None:
        super().__init__(num_classes=num_classes, model_version=model_version)
        if not (0.0 <= dropout < 1.0):
            raise ModelError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        self.dropout = float(dropout)
        self.width_factor = float(width_factor)
        self._hub_backed = False

        if pretrained:
            self._init_pretrained_hub_backbone(num_classes)
            return

        c_stem = _round_width(24, self.width_factor)
        c2 = _round_width(24, self.width_factor)
        c3 = _round_width(48, self.width_factor)
        c4 = _round_width(96, self.width_factor)
        c5 = _round_width(192, self.width_factor)
        c_proj = _round_width(432, self.width_factor)
        c_head = 2048

        self.stem = nn.Sequential(
            nn.Conv3d(3, c_stem, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False),
            nn.Conv3d(c_stem, c_stem, kernel_size=(5, 1, 1), stride=(1, 1, 1), padding=(2, 0, 0), groups=c_stem, bias=False),
            nn.BatchNorm3d(c_stem),
            nn.ReLU(inplace=True),
        )
        self.stage2 = self._make_stage(c_stem, c2, num_blocks=3, spatial_stride=2, expand=2.25)
        self.stage3 = self._make_stage(c2, c3, num_blocks=5, spatial_stride=2, expand=2.25)
        self.stage4 = self._make_stage(c3, c4, num_blocks=11, spatial_stride=2, expand=2.25)
        self.stage5 = self._make_stage(c4, c5, num_blocks=7, spatial_stride=2, expand=2.25)

        self.conv5 = nn.Sequential(
            nn.Conv3d(c5, c_proj, kernel_size=1, bias=False),
            nn.BatchNorm3d(c_proj),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head_proj = nn.Sequential(
            nn.Linear(c_proj, c_head, bias=False),
            nn.ReLU(inplace=True),
        )
        self.fc: nn.Module = (
            nn.Sequential(nn.Dropout(p=self.dropout), nn.Linear(c_head, num_classes))
            if self.dropout > 0.0
            else nn.Linear(c_head, num_classes)
        )

    def _init_pretrained_hub_backbone(self, num_classes: int) -> None:
        try:
            hub_model = torch.hub.load("facebookresearch/pytorchvideo", "x3d_m", pretrained=True)
            in_features = int(hub_model.blocks[-1].proj.in_features)
            hub_model.blocks[-1].proj = (
                nn.Sequential(nn.Dropout(p=self.dropout), nn.Linear(in_features, num_classes))
                if self.dropout > 0.0
                else nn.Linear(in_features, num_classes)
            )
            self.hub_backbone = hub_model
            self._hub_backed = True
        except Exception as exc:
            raise ModelError(
                f"Failed loading pretrained X3D-M from pytorchvideo/torch.hub ({exc}). "
                "Install 'pytorchvideo' with Internet access, run x3d_m with pretrained=false, "
                "or use Torchvision-native pretrained models ('r3d_18', 'r2plus1d_18', 'swin3d_t')."
            ) from exc

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        spatial_stride: int,
        expand: float,
    ) -> nn.Sequential:
        blocks: list[nn.Module] = []
        inner = _round_width(out_channels, expand, divisor=8)
        for idx in range(num_blocks):
            blocks.append(
                X3DBottleneck(
                    in_channels=in_channels if idx == 0 else out_channels,
                    out_channels=out_channels,
                    inner_channels=inner,
                    spatial_stride=spatial_stride if idx == 0 else 1,
                    use_se=(idx % 2 == 0),
                )
            )
        return nn.Sequential(*blocks)

    def _layer_group_map(self) -> dict[str, nn.Module]:
        if self._hub_backed:
            return {
                "stem": self.hub_backbone.blocks[0],
                "stage2": self.hub_backbone.blocks[1],
                "stage3": self.hub_backbone.blocks[2],
                "stage4": self.hub_backbone.blocks[3],
                "stage5": self.hub_backbone.blocks[4],
                "fc": self.hub_backbone.blocks[5],
            }
        return {
            "stem": self.stem,
            "stage2": self.stage2,
            "stage3": self.stage3,
            "stage4": self.stage4,
            "stage5": self.stage5,
            "conv5": self.conv5,
            "head_proj": self.head_proj,
            "fc": self.fc,
        }

    def available_layer_groups(self) -> list[str]:
        return list(self._layer_group_map().keys())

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
        unknown = [n for n in layer_names if n not in groups]
        if unknown:
            raise ModelError(f"Unknown X3D-M layer group(s): {unknown}. Available: {list(groups.keys())}")
        targets = list(dict.fromkeys([*layer_names, "fc"]))
        for name in targets:
            for param in groups[name].parameters():
                param.requires_grad = True
        return targets

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ModelError(f"X3DMBehaviorModel expects 5D [B, C, T, H, W], got {tuple(x.shape)}.")
        if self._hub_backed:
            return self.hub_backbone(x)
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.conv5(x)
        x = self.pool(x).flatten(1)
        x = self.head_proj(x)
        return self.fc(x)

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "dropout": self.dropout,
            "width_factor": self.width_factor,
        }
