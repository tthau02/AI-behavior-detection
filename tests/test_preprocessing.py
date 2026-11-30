"""Unit tests for video reading, padding, corruption handling, preprocessing, and augmentation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from core.config import AugmentationConfig, PreprocessingConfig
from core.exceptions import CorruptedVideoError
from data.transforms import VideoPreprocessor
from data.video_io import probe_video, read_video_clip, sample_frame_indices


def test_video_preprocessing_tensor_shape_and_normalization(short_synthetic_video: Path) -> None:
    prep_cfg = PreprocessingConfig(num_frames=16, image_size=112, channels=3)
    preprocessor = VideoPreprocessor(preprocessing=prep_cfg, is_train=False)

    clip = read_video_clip(short_synthetic_video, num_frames=16, pad_mode="repeat_last")
    assert clip.shape[0] == 16
    assert clip.shape[-1] == 3
    assert clip.dtype == np.uint8

    tensor = preprocessor(clip)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.dtype == torch.float32
    assert tuple(tensor.shape) == (3, 16, 112, 112)
    assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("pad_mode", ["repeat_last", "loop", "reflect"])
def test_short_video_and_single_frame_padding(
    short_synthetic_video: Path,
    single_frame_video: Path,
    pad_mode: str,
) -> None:
    clip_short = read_video_clip(short_synthetic_video, num_frames=16, pad_mode=pad_mode)
    assert clip_short.shape[0] == 16

    clip_single = read_video_clip(single_frame_video, num_frames=16, pad_mode=pad_mode)
    assert clip_single.shape[0] == 16

    indices = sample_frame_indices(total_frames=5, num_frames=16, pad_mode=pad_mode)
    assert len(indices) == 16
    assert all(0 <= i < 5 for i in indices)


def test_bgr_to_rgb_color_conversion(tmp_path: Path) -> None:
    """Write a pure BGR-blue video (B=255, G=0, R=0) and verify read_video_clip returns RGB blue (R=0, G=0, B=255)."""
    vid_path = tmp_path / "pure_blue.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64))
    bgr_blue = np.zeros((64, 64, 3), dtype=np.uint8)
    bgr_blue[:, :, 0] = 255  # Pure blue in OpenCV BGR
    for _ in range(8):
        writer.write(bgr_blue)
    writer.release()

    clip_rgb = read_video_clip(vid_path, num_frames=4)
    mean_rgb = clip_rgb.mean(axis=(0, 1, 2))
    # Channel 2 (Blue in RGB) must dominate Channel 0 (Red in RGB)
    assert mean_rgb[2] > 200.0
    assert mean_rgb[0] < 50.0


def test_corrupted_video_raises_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"corrupted_header_12345")

    meta = probe_video(bad_file)
    assert meta.readable is False
    assert meta.num_frames == 0

    with pytest.raises(CorruptedVideoError):
        read_video_clip(bad_file, num_frames=16)


def test_train_augmentation_is_clip_consistent_and_eval_is_deterministic() -> None:
    prep_cfg = PreprocessingConfig(num_frames=8, image_size=64, resize_short_side=72)
    aug_cfg = AugmentationConfig(
        enabled=True,
        random_horizontal_flip_prob=1.0,  # Force horizontal flip
        random_crop_scale_min=0.85,
        random_crop_scale_max=0.95,
        color_jitter_enabled=True,
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
    )

    # Identical frame repeated T times -> after clip-consistent augmentation, ALL T frames MUST remain identical!
    base_frame = np.zeros((96, 128, 3), dtype=np.uint8)
    base_frame[:, :64, 0] = 200  # Left half bright red
    base_frame[:, 64:, 2] = 180  # Right half bright blue
    clip = np.stack([base_frame.copy() for _ in range(8)], axis=0)

    train_prep = VideoPreprocessor(prep_cfg, augmentation=aug_cfg, is_train=True)
    out_train = train_prep(clip, rng=np.random.default_rng(123))
    assert tuple(out_train.shape) == (3, 8, 64, 64)
    for t in range(1, 8):
        assert torch.allclose(out_train[:, 0], out_train[:, t], atol=1e-6)

    # Evaluation transform must be 100% deterministic across calls
    eval_prep = VideoPreprocessor(prep_cfg, augmentation=aug_cfg, is_train=False)
    out_eval_1 = eval_prep(clip)
    out_eval_2 = eval_prep(clip)
    assert torch.equal(out_eval_1, out_eval_2)
