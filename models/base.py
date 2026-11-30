"""Abstract base model interface for extensible video behavior recognition architectures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import torch
import torch.nn as nn


class BaseVideoModel(nn.Module, ABC):
    """Base contract for video action/behavior classification models.

    Future architectures (e.g., SlowFast, VideoMAE, X3D, MViT) should subclass
    BaseVideoModel and register themselves with ModelFactory so Training,
    Evaluation, Inference, and ONNX export work without modifying core code.
    """

    architecture_name: str = "base_video_model"

    def __init__(self, num_classes: int, model_version: str = "1.0.0") -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")
        self._num_classes = int(num_classes)
        self._model_version = str(model_version)

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def model_version(self) -> str:
        return self._model_version

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass on input clip batch [B, C, T, H, W] -> logits [B, num_classes]."""

    @abstractmethod
    def available_layer_groups(self) -> list[str]:
        """Return ordered names of fine-tunable layer groups (e.g., stem, layer1..4, fc)."""

    @abstractmethod
    def freeze_backbone(self) -> None:
        """Freeze backbone parameters while leaving the classification head trainable."""

    @abstractmethod
    def unfreeze_backbone(self) -> None:
        """Unfreeze all model parameters for full fine-tuning."""

    @abstractmethod
    def unfreeze_layers(self, layer_names: Sequence[str]) -> list[str]:
        """Selectively unfreeze named layer groups (keeping classification head trainable)."""

    @abstractmethod
    def get_model_kwargs(self) -> dict[str, Any]:
        """Return constructor kwargs (excluding pretrained) for exact checkpoint reconstruction."""

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
        }

    def get_export_input_shape(
        self,
        batch_size: int = 1,
        num_frames: int = 16,
        image_size: int = 112,
        channels: int = 3,
    ) -> tuple[int, int, int, int, int]:
        return (batch_size, channels, num_frames, image_size, image_size)
