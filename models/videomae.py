"""VideoMAE Transformer architecture integrated via HuggingFace Transformers."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from core.exceptions import ModelError
from models.base import BaseVideoModel
from models.factory import ModelFactory

DEFAULT_VIDEOMAE_MODEL = "MCG-NJU/videomae-base-finetuned-kinetics"


@ModelFactory.register("videomae")
class VideoMAEBehaviorModel(BaseVideoModel):
    """VideoMAE Vision Transformer adapter accepting standard [B, C, T, H, W] clips.

    - pretrained=True: loads official Kinetics-400 VideoMAE weights from HuggingFace Hub
      (cached locally after first download).
    - pretrained=False: instantiates strictly offline from VideoMAEConfig with zero
      Internet access, adapting seamlessly to 112x112 or 224x224 inputs.
    """

    architecture_name: str = "videomae"

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        dropout: float = 0.1,
        image_size: int = 112,
        num_frames: int = 16,
        patch_size: int = 16,
        tubelet_size: int = 2,
        hidden_size: int = 384,
        num_hidden_layers: int = 6,
        num_attention_heads: int = 6,
        pretrained_model_name: str = DEFAULT_VIDEOMAE_MODEL,
        model_version: str = "2.0.0",
    ) -> None:
        super().__init__(num_classes=num_classes, model_version=model_version)
        try:
            from transformers import VideoMAEConfig, VideoMAEForVideoClassification
        except ImportError as exc:
            raise ModelError(
                "VideoMAE requires 'transformers'. Install Phase 2 dependencies: "
                "pip install -r requirements-phase2.txt"
            ) from exc

        self.dropout = float(dropout)
        self.image_size = int(image_size)
        self.num_frames = int(num_frames)
        self.patch_size = int(patch_size)
        self.tubelet_size = int(tubelet_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.pretrained_model_name = str(pretrained_model_name)

        if pretrained:
            try:
                self.backbone = VideoMAEForVideoClassification.from_pretrained(
                    self.pretrained_model_name,
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True,
                )
                self.image_size = int(self.backbone.config.image_size)
                self.num_frames = int(self.backbone.config.num_frames)
                self.hidden_size = int(self.backbone.config.hidden_size)
                self.num_hidden_layers = int(self.backbone.config.num_hidden_layers)
                self.num_attention_heads = int(self.backbone.config.num_attention_heads)
            except Exception as exc:
                raise ModelError(
                    f"Failed loading pretrained VideoMAE '{self.pretrained_model_name}': {exc}"
                ) from exc
        else:
            cfg = VideoMAEConfig(
                image_size=self.image_size,
                patch_size=self.patch_size,
                num_channels=3,
                num_frames=self.num_frames,
                tubelet_size=self.tubelet_size,
                hidden_size=self.hidden_size,
                num_hidden_layers=self.num_hidden_layers,
                num_attention_heads=self.num_attention_heads,
                intermediate_size=self.hidden_size * 4,
                hidden_dropout_prob=self.dropout,
                attention_probs_dropout_prob=self.dropout,
                num_labels=num_classes,
            )
            self.backbone = VideoMAEForVideoClassification(cfg)

    def _layer_group_map(self) -> dict[str, nn.Module]:
        layers = self.backbone.videomae.encoder.layer
        mid = max(1, len(layers) // 2)
        return {
            "embeddings": self.backbone.videomae.embeddings,
            "encoder_early": nn.ModuleList(layers[:mid]),
            "encoder_late": nn.ModuleList(layers[mid:]),
            "fc": self.backbone.classifier,
        }

    def available_layer_groups(self) -> list[str]:
        return ["embeddings", "encoder_early", "encoder_late", "fc"]

    def freeze_backbone(self) -> None:
        for param in self.backbone.videomae.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def unfreeze_layers(self, layer_names: Sequence[str]) -> list[str]:
        groups = self._layer_group_map()
        unknown = [n for n in layer_names if n not in groups]
        if unknown:
            raise ModelError(f"Unknown VideoMAE layer group(s): {unknown}. Available: {list(groups.keys())}")
        targets = list(dict.fromkeys([*layer_names, "fc"]))
        for name in targets:
            for param in groups[name].parameters():
                param.requires_grad = True
        return targets

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ModelError(f"VideoMAEBehaviorModel expects 5D [B, C, T, H, W], got {tuple(x.shape)}.")
        # Resize spatially if input resolution differs from VideoMAE's positional embeddings
        if x.shape[-2] != self.image_size or x.shape[-1] != self.image_size:
            b, c, t, _, _ = x.shape
            x_flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, x.shape[-2], x.shape[-1])
            x_flat = nn.functional.interpolate(
                x_flat, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
            )
            pixel_values = x_flat.reshape(b, t, c, self.image_size, self.image_size)
        else:
            # [B, C, T, H, W] -> [B, T, C, H, W] expected by HuggingFace VideoMAE
            pixel_values = x.permute(0, 2, 1, 3, 4).contiguous()
        return self.backbone(pixel_values=pixel_values).logits

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "dropout": self.dropout,
            "image_size": self.image_size,
            "num_frames": self.num_frames,
            "patch_size": self.patch_size,
            "tubelet_size": self.tubelet_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "pretrained_model_name": self.pretrained_model_name,
        }
