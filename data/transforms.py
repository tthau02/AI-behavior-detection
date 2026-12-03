"""Shared clip preprocessing and temporally consistent video augmentation pipeline."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np
import torch

from core.config import AugmentationConfig, PreprocessingConfig
from core.constants import KINETICS400_MEAN, KINETICS400_STD


class VideoPreprocessor:
    """Shared clip preprocessing pipeline used identically across Train, Eval, and Inference.

    Input:
        RGB uint8 numpy array of shape [T, H, W, 3] or sequence of [H, W, 3] frames.
    Output:
        Float32 torch.Tensor of shape [C, T, H, W], normalized for R3D-18 Kinetics-400.

    Augmentation guarantee:
        In training mode, all random spatial and photometric parameters are sampled
        ONCE per clip and applied identically to every frame in the clip so motion
        continuity is preserved. In evaluation/inference mode, zero randomness is used.
    """

    def __init__(
        self,
        preprocessing: PreprocessingConfig,
        augmentation: AugmentationConfig | None = None,
        is_train: bool = False,
    ) -> None:
        self.preprocessing = preprocessing
        self.augmentation = augmentation or AugmentationConfig(enabled=False)
        self.is_train = bool(is_train)

        self.mean = torch.tensor(self.preprocessing.mean, dtype=torch.float32).view(3, 1, 1, 1)
        self.std = torch.tensor(self.preprocessing.std, dtype=torch.float32).view(3, 1, 1, 1)

    def __call__(
        self,
        clip: np.ndarray | Sequence[np.ndarray],
        rng: np.random.Generator | None = None,
        *,
        preserve_full_frame: bool = False,
    ) -> torch.Tensor:
        frames = np.asarray(clip, dtype=np.uint8) if not isinstance(clip, np.ndarray) else clip
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(
                f"Expected clip of shape [T, H, W, 3], got shape {tuple(frames.shape)}."
            )

        if self.is_train and self.augmentation.enabled:
            processed = self._apply_train_transforms(frames, rng=rng)
        elif preserve_full_frame:
            processed = self._fit_full_frame(frames)
        else:
            processed = self._apply_eval_transforms(frames)

        # [T, H, W, C] uint8 -> [C, T, H, W] float32 in [0, 1]
        tensor = torch.from_numpy(np.ascontiguousarray(processed)).permute(3, 0, 1, 2).float()
        tensor.div_(255.0)
        tensor = (tensor - self.mean) / self.std
        return tensor

    def _fit_full_frame(self, frames: np.ndarray) -> np.ndarray:
        _, height, width, _ = frames.shape
        size = self.preprocessing.image_size
        scale = size / max(height, width)
        resized_height = max(1, round(height * scale))
        resized_width = max(1, round(width * scale))
        top = (size - resized_height) // 2
        left = (size - resized_width) // 2
        padding = np.rint(np.asarray(self.preprocessing.mean) * 255).astype(np.uint8)
        result = np.empty((len(frames), size, size, 3), dtype=np.uint8)
        result[:] = padding
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        for index, frame in enumerate(frames):
            result[index, top : top + resized_height, left : left + resized_width] = cv2.resize(
                frame, (resized_width, resized_height), interpolation=interpolation,
            )
        return result

    def _resize_short_side(self, frames: np.ndarray, short_side: int) -> np.ndarray:
        _, h, w, _ = frames.shape
        target_short = max(short_side, self.preprocessing.image_size)
        if min(h, w) == target_short:
            return frames
        if h <= w:
            new_h = target_short
            new_w = max(self.preprocessing.image_size, int(round(w * (target_short / h))))
        else:
            new_w = target_short
            new_h = max(self.preprocessing.image_size, int(round(h * (target_short / w))))
        resized = [
            cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            for frame in frames
        ]
        return np.stack(resized, axis=0)

    def _apply_eval_transforms(self, frames: np.ndarray) -> np.ndarray:
        resized = self._resize_short_side(frames, self.preprocessing.resize_short_side)
        _, h, w, _ = resized.shape
        size = self.preprocessing.image_size
        y0 = max(0, (h - size) // 2)
        x0 = max(0, (w - size) // 2)
        cropped = resized[:, y0 : y0 + size, x0 : x0 + size, :]
        if cropped.shape[1] != size or cropped.shape[2] != size:
            cropped = np.stack(
                [cv2.resize(f, (size, size), interpolation=cv2.INTER_LINEAR) for f in cropped],
                axis=0,
            )
        return cropped

    def _apply_train_transforms(
        self,
        frames: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        gen = rng if rng is not None else np.random.default_rng()
        resized = self._resize_short_side(frames, self.preprocessing.resize_short_side)
        _, h, w, _ = resized.shape
        size = self.preprocessing.image_size

        # 1. Clip-consistent multi-scale framing: random zoom-out padding OR random scale crop
        if float(gen.random()) < self.augmentation.random_zoom_out_prob:
            base_side = min(h, w)
            crop_scale = float(gen.uniform(max(0.8, self.augmentation.random_crop_scale_min), 1.0))
            crop_side = max(16, min(h, w, int(round(base_side * crop_scale))))
            y0 = int(gen.integers(0, max(1, h - crop_side + 1)))
            x0 = int(gen.integers(0, max(1, w - crop_side + 1)))
            cropped = resized[:, y0 : y0 + crop_side, x0 : x0 + crop_side, :]

            z_scale = float(
                gen.uniform(
                    self.augmentation.random_zoom_out_scale_min,
                    self.augmentation.random_zoom_out_scale_max,
                )
            )
            inner_side = max(16, min(size - 2, int(round(size * z_scale)))) if z_scale < 0.98 else size
            if inner_side < size:
                top = int(gen.integers(0, size - inner_side + 1))
                left = int(gen.integers(0, size - inner_side + 1))
                bottom = size - inner_side - top
                right = size - inner_side - left
                out = np.stack(
                    [
                        cv2.copyMakeBorder(
                            cv2.resize(f, (inner_side, inner_side), interpolation=cv2.INTER_AREA),
                            top,
                            bottom,
                            left,
                            right,
                            borderType=cv2.BORDER_REPLICATE,
                        )
                        for f in cropped
                    ],
                    axis=0,
                )
            else:
                out = np.stack(
                    [cv2.resize(f, (size, size), interpolation=cv2.INTER_LINEAR) for f in cropped],
                    axis=0,
                )
        else:
            scale = float(
                gen.uniform(
                    self.augmentation.random_crop_scale_min,
                    self.augmentation.random_crop_scale_max,
                )
            )
            base_side = min(h, w)
            crop_side = max(16, int(round(base_side * scale)))
            crop_side = min(crop_side, h, w)
            y0 = int(gen.integers(0, max(1, h - crop_side + 1)))
            x0 = int(gen.integers(0, max(1, w - crop_side + 1)))
            cropped = resized[:, y0 : y0 + crop_side, x0 : x0 + crop_side, :]
            out = np.stack(
                [cv2.resize(f, (size, size), interpolation=cv2.INTER_LINEAR) for f in cropped],
                axis=0,
            )

        # 2. Clip-consistent horizontal flip
        if float(gen.random()) < self.augmentation.random_horizontal_flip_prob:
            out = out[:, :, ::-1, :].copy()

        # 3. Clip-consistent photometric color jitter (brightness, contrast, saturation)
        if self.augmentation.color_jitter_enabled:
            b_delta = self.augmentation.brightness
            c_delta = self.augmentation.contrast
            s_delta = self.augmentation.saturation

            brightness_factor = float(gen.uniform(max(0.0, 1.0 - b_delta), 1.0 + b_delta))
            contrast_factor = float(gen.uniform(max(0.0, 1.0 - c_delta), 1.0 + c_delta))
            saturation_factor = float(gen.uniform(max(0.0, 1.0 - s_delta), 1.0 + s_delta))

            out_f = out.astype(np.float32)
            # Brightness
            if abs(brightness_factor - 1.0) > 1e-4:
                out_f = out_f * brightness_factor
            # Contrast around clip mean luminance
            if abs(contrast_factor - 1.0) > 1e-4:
                mean_val = out_f.mean(axis=(1, 2, 3), keepdims=True)
                out_f = (out_f - mean_val) * contrast_factor + mean_val
            # Saturation (blend with RGB grayscale)
            if abs(saturation_factor - 1.0) > 1e-4:
                gray = (
                    0.299 * out_f[..., 0:1]
                    + 0.587 * out_f[..., 1:2]
                    + 0.114 * out_f[..., 2:3]
                )
                out_f = gray + (out_f - gray) * saturation_factor
            out = np.clip(out_f, 0.0, 255.0).astype(np.uint8)

        return out

    def to_metadata(self) -> dict[str, Any]:
        """Serialize deterministic preprocessing parameters for checkpoint/ONNX portability."""
        return {
            "num_frames": self.preprocessing.num_frames,
            "image_size": self.preprocessing.image_size,
            "resize_short_side": self.preprocessing.resize_short_side,
            "channels": self.preprocessing.channels,
            "clip_duration_sec": self.preprocessing.clip_duration_sec,
            "pad_mode": self.preprocessing.pad_mode,
            "mean": list(self.preprocessing.mean),
            "std": list(self.preprocessing.std),
            "sampling_strategy": self.preprocessing.sampling_strategy,
            "tensor_layout": "C,T,H,W",
            "color_space": "RGB",
        }

    @classmethod
    def from_metadata(
        cls,
        metadata: dict[str, Any],
        augmentation: AugmentationConfig | None = None,
        is_train: bool = False,
    ) -> VideoPreprocessor:
        """Reconstruct VideoPreprocessor from checkpoint or ONNX metadata dict."""
        prep = PreprocessingConfig(
            num_frames=int(metadata.get("num_frames", 16)),
            image_size=int(metadata.get("image_size", 112)),
            resize_short_side=int(metadata.get("resize_short_side", 128)),
            channels=int(metadata.get("channels", 3)),
            clip_duration_sec=float(metadata.get("clip_duration_sec", 2.0)),
            pad_mode=str(metadata.get("pad_mode", "repeat_last")),
            mean=[float(x) for x in metadata.get("mean", list(KINETICS400_MEAN))],
            std=[float(x) for x in metadata.get("std", list(KINETICS400_STD))],
            sampling_strategy=str(metadata.get("sampling_strategy", "uniform")),
        )
        return cls(preprocessing=prep, augmentation=augmentation, is_train=is_train)


def build_video_transform(
    preprocessing: PreprocessingConfig,
    augmentation: AugmentationConfig | None = None,
    is_train: bool = False,
) -> VideoPreprocessor:
    """Factory helper returning a configured VideoPreprocessor."""
    return VideoPreprocessor(
        preprocessing=preprocessing,
        augmentation=augmentation,
        is_train=is_train,
    )
