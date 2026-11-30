"""SlowFast dual-pathway 3D ResNet architecture registered with ModelFactory."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from core.exceptions import ModelError
from models.base import BaseVideoModel
from models.factory import ModelFactory


class _Bottleneck3D(nn.Module):
    """3D ResNet bottleneck with optional temporal convolution in the first 1x1x1 layer."""

    expansion: int = 4

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        spatial_stride: int = 1,
        temporal_kernel: int = 1,
    ) -> None:
        super().__init__()
        out_channels = mid_channels * self.expansion
        t_pad = temporal_kernel // 2

        self.conv1 = nn.Conv3d(
            in_channels,
            mid_channels,
            kernel_size=(temporal_kernel, 1, 1),
            padding=(t_pad, 0, 0),
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(mid_channels)

        self.conv2 = nn.Conv3d(
            mid_channels,
            mid_channels,
            kernel_size=(1, 3, 3),
            stride=(1, spatial_stride, spatial_stride),
            padding=(0, 1, 1),
            bias=False,
        )
        self.bn2 = nn.BatchNorm3d(mid_channels)

        self.conv3 = nn.Conv3d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if spatial_stride != 1 or in_channels != out_channels:
            self.downsample: nn.Module = nn.Sequential(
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
            self.downsample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class _LateralFusion(nn.Module):
    """Time-strided 3D convolution fusing Fast pathway into Slow pathway."""

    def __init__(self, fast_channels: int, alpha: int = 4, fusion_ratio: int = 2) -> None:
        super().__init__()
        out_ch = fast_channels * fusion_ratio
        self.conv = nn.Conv3d(
            fast_channels,
            out_ch,
            kernel_size=(5, 1, 1),
            stride=(alpha, 1, 1),
            padding=(2, 0, 0),
            bias=False,
        )
        self.bn = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, slow: torch.Tensor, fast: torch.Tensor) -> torch.Tensor:
        fused = self.relu(self.bn(self.conv(fast)))
        # Ensure temporal match even when T is not an exact multiple of alpha
        if fused.size(2) != slow.size(2):
            fused = nn.functional.interpolate(
                fused, size=slow.shape[2:], mode="trilinear", align_corners=False
            )
        return torch.cat([slow, fused], dim=1)


@ModelFactory.register("slowfast_r50")
class SlowFastR50BehaviorModel(BaseVideoModel):
    """SlowFast R50 dual-pathway video recognition model (Feichtenhofer et al., ICCV 2019).

    Accepts a single standard clip tensor [B, C, T, H, W] and splits it internally into:
      - Slow pathway (stride alpha=4, high spatial semantics)
      - Fast pathway (full T frames, beta=1/8 channels, fine temporal motion)
    """

    architecture_name: str = "slowfast_r50"

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        dropout: float = 0.5,
        alpha: int = 4,
        beta_inv: int = 8,
        model_version: str = "2.0.0",
    ) -> None:
        super().__init__(num_classes=num_classes, model_version=model_version)
        if not (0.0 <= dropout < 1.0):
            raise ModelError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        if alpha < 2:
            raise ModelError(f"SlowFast alpha must be >= 2, got {alpha}.")

        self.dropout = float(dropout)
        self.alpha = int(alpha)
        self.beta_inv = int(beta_inv)
        self._hub_backed = False

        if pretrained:
            self._init_pretrained_hub_backbone(num_classes)
            return

        # Base channel widths (Slow vs Fast)
        slow_c = 64
        fast_c = max(8, slow_c // self.beta_inv)
        fusion_mult = 2

        self.slow_stem = nn.Sequential(
            nn.Conv3d(3, slow_c, kernel_size=(1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_c),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        self.fast_stem = nn.Sequential(
            nn.Conv3d(3, fast_c, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(fast_c),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        self.fuse_stem = _LateralFusion(fast_c, alpha=self.alpha, fusion_ratio=fusion_mult)

        # Stage 1 (res2): 3 blocks
        s1_in = slow_c + fast_c * fusion_mult
        self.slow_layer1 = self._make_stage(s1_in, 64, blocks=3, stride=1, t_kernel=1)
        self.fast_layer1 = self._make_stage(fast_c, fast_c, blocks=3, stride=1, t_kernel=3)
        self.fuse_1 = _LateralFusion(fast_c * 4, alpha=self.alpha, fusion_ratio=fusion_mult)

        # Stage 2 (res3): 4 blocks
        s2_in = 256 + (fast_c * 4) * fusion_mult
        self.slow_layer2 = self._make_stage(s2_in, 128, blocks=4, stride=2, t_kernel=1)
        self.fast_layer2 = self._make_stage(fast_c * 4, fast_c * 2, blocks=4, stride=2, t_kernel=3)
        self.fuse_2 = _LateralFusion(fast_c * 8, alpha=self.alpha, fusion_ratio=fusion_mult)

        # Stage 3 (res4): 6 blocks (temporal conv enabled in slow pathway)
        s3_in = 512 + (fast_c * 8) * fusion_mult
        self.slow_layer3 = self._make_stage(s3_in, 256, blocks=6, stride=2, t_kernel=3)
        self.fast_layer3 = self._make_stage(fast_c * 8, fast_c * 4, blocks=6, stride=2, t_kernel=3)
        self.fuse_3 = _LateralFusion(fast_c * 16, alpha=self.alpha, fusion_ratio=fusion_mult)

        # Stage 4 (res5): 3 blocks
        s4_in = 1024 + (fast_c * 16) * fusion_mult
        self.slow_layer4 = self._make_stage(s4_in, 512, blocks=3, stride=2, t_kernel=3)
        self.fast_layer4 = self._make_stage(fast_c * 16, fast_c * 8, blocks=3, stride=2, t_kernel=3)

        self.pool = nn.AdaptiveAvgPool3d(1)
        head_in = 2048 + fast_c * 32
        self.fc: nn.Module = (
            nn.Sequential(nn.Dropout(p=self.dropout), nn.Linear(head_in, num_classes))
            if self.dropout > 0.0
            else nn.Linear(head_in, num_classes)
        )

    def _init_pretrained_hub_backbone(self, num_classes: int) -> None:
        try:
            hub_model = torch.hub.load("facebookresearch/pytorchvideo", "slowfast_r50", pretrained=True)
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
                f"Failed loading pretrained SlowFast-R50 from pytorchvideo/torch.hub ({exc}). "
                "Install 'pytorchvideo' with Internet access, train slowfast_r50 with pretrained=false, "
                "or use Torchvision-native pretrained models ('r3d_18', 'r2plus1d_18', 'swin3d_t')."
            ) from exc

    @staticmethod
    def _make_stage(
        in_channels: int,
        mid_channels: int,
        blocks: int,
        stride: int,
        t_kernel: int,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        for idx in range(blocks):
            layers.append(
                _Bottleneck3D(
                    in_channels=in_channels if idx == 0 else mid_channels * _Bottleneck3D.expansion,
                    mid_channels=mid_channels,
                    spatial_stride=stride if idx == 0 else 1,
                    temporal_kernel=t_kernel,
                )
            )
        return nn.Sequential(*layers)

    def _layer_group_map(self) -> dict[str, nn.Module]:
        if self._hub_backed:
            return {
                "stem": self.hub_backbone.blocks[0],
                "layer1": self.hub_backbone.blocks[1],
                "layer2": self.hub_backbone.blocks[2],
                "layer3": self.hub_backbone.blocks[3],
                "layer4": self.hub_backbone.blocks[4],
                "fc": self.hub_backbone.blocks[-1],
            }
        return {
            "stem": nn.ModuleList([self.slow_stem, self.fast_stem, self.fuse_stem]),
            "layer1": nn.ModuleList([self.slow_layer1, self.fast_layer1, self.fuse_1]),
            "layer2": nn.ModuleList([self.slow_layer2, self.fast_layer2, self.fuse_2]),
            "layer3": nn.ModuleList([self.slow_layer3, self.fast_layer3, self.fuse_3]),
            "layer4": nn.ModuleList([self.slow_layer4, self.fast_layer4]),
            "fc": self.fc,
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
            raise ModelError(f"Unknown SlowFast layer group(s): {unknown}. Available: {list(groups.keys())}")
        targets = list(dict.fromkeys([*layer_names, "fc"]))
        for name in targets:
            for param in groups[name].parameters():
                param.requires_grad = True
        return targets

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ModelError(f"SlowFastR50BehaviorModel expects 5D [B, C, T, H, W], got {tuple(x.shape)}.")
        slow_in = x[:, :, :: self.alpha, :, :]
        fast_in = x
        if self._hub_backed:
            return self.hub_backbone([slow_in, fast_in])

        s = self.slow_stem(slow_in)
        f = self.fast_stem(fast_in)
        s = self.fuse_stem(s, f)

        s = self.slow_layer1(s)
        f = self.fast_layer1(f)
        s = self.fuse_1(s, f)

        s = self.slow_layer2(s)
        f = self.fast_layer2(f)
        s = self.fuse_2(s, f)

        s = self.slow_layer3(s)
        f = self.fast_layer3(f)
        s = self.fuse_3(s, f)

        s = self.slow_layer4(s)
        f = self.fast_layer4(f)

        pooled = torch.cat([self.pool(s).flatten(1), self.pool(f).flatten(1)], dim=1)
        return self.fc(pooled)

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "dropout": self.dropout,
            "alpha": self.alpha,
            "beta_inv": self.beta_inv,
        }
