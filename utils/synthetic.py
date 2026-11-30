"""Synthetic video and dataset generator STRICTLY for technical smoke/integration testing.

IMPORTANT:
    Synthetic videos produced by this module test pipeline mechanics ONLY (I/O,
    preprocessing, GPU execution, checkpointing, ONNX export). They MUST NEVER be
    used to evaluate or claim real-world fighting/behavior recognition capability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


def create_synthetic_video(
    output_path: str | Path,
    num_frames: int = 24,
    fps: float = 12.0,
    width: int = 160,
    height: int = 120,
    pattern: str = "normal",
    seed: int = 0,
) -> Path:
    """Create a synthetic MP4/AVI video file using OpenCV for technical testing."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Prefer mp4v for .mp4 and MJPG for .avi; fall back gracefully if needed
    ext = path.suffix.lower()
    fourcc_candidates = ["mp4v", "avc1", "MJPG"] if ext == ".mp4" else ["MJPG", "XVID", "mp4v"]

    writer = None
    for code in fourcc_candidates:
        fourcc = cv2.VideoWriter_fourcc(*code)
        candidate = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
        if candidate.isOpened():
            writer = candidate
            break
        candidate.release()

    if writer is None:
        raise RuntimeError(f"OpenCV VideoWriter failed to open output video: {path}")

    base_color = (
        int(rng.integers(40, 110)),
        int(rng.integers(100, 180)),
        int(rng.integers(40, 110)),
    )
    if pattern == "fighting":
        base_color = (
            int(rng.integers(30, 80)),
            int(rng.integers(30, 80)),
            int(rng.integers(140, 220)),
        )

    try:
        for frame_idx in range(num_frames):
            frame = np.full((height, width, 3), base_color, dtype=np.uint8)
            noise = rng.integers(-12, 13, size=(height, width, 3), dtype=np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            if pattern == "fighting":
                # Rapid oscillating geometric motion (purely synthetic pattern)
                cx = int(width * 0.5 + np.sin(frame_idx * 1.4) * (width * 0.3))
                cy = int(height * 0.5 + np.cos(frame_idx * 1.7) * (height * 0.25))
                cv2.circle(frame, (cx, cy), 18, (255, 255, 255), -1)
                cv2.line(frame, (0, (frame_idx * 9) % height), (width, height - (frame_idx * 9) % height), (0, 255, 255), 3)
            else:
                # Slow horizontal drift (purely synthetic pattern)
                x0 = int((frame_idx * 3) % max(1, width - 30))
                y0 = height // 3
                cv2.rectangle(frame, (x0, y0), (x0 + 28, y0 + 28), (220, 220, 220), -1)

            writer.write(frame)
    finally:
        writer.release()

    return path


def create_synthetic_dataset(
    raw_dir: str | Path,
    classes: Sequence[str] = ("normal", "fighting"),
    videos_per_class: int = 10,
    num_frames: int = 24,
    fps: float = 12.0,
    width: int = 160,
    height: int = 120,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Generate a temporary synthetic dataset directory with source-grouped clip filenames."""
    base = Path(raw_dir)
    created: dict[str, list[Path]] = {}
    counter = seed
    for cls_name in classes:
        cls_dir = base / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        cls_paths: list[Path] = []
        for idx in range(videos_per_class):
            group_idx = idx // 2  # 2 clips per synthetic source group to exercise group split
            clip_idx = idx % 2
            filename = f"synth_{cls_name}_src{group_idx:02d}__clip{clip_idx:02d}.mp4"
            out_path = create_synthetic_video(
                output_path=cls_dir / filename,
                num_frames=num_frames,
                fps=fps,
                width=width,
                height=height,
                pattern=cls_name,
                seed=counter,
            )
            counter += 1
            cls_paths.append(out_path)
        created[cls_name] = cls_paths
    return created
