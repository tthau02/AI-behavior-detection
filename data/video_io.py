"""OpenCV-based video probing, temporal sampling, padding, and lazy clip decoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from core.exceptions import CorruptedVideoError


@dataclass(frozen=True)
class VideoMetadata:
    """Technical metadata probed from a video file without loading it into RAM."""

    readable: bool
    num_frames: int
    fps: float
    width: int
    height: int
    duration_sec: float
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Inspect a video file with OpenCV and verify at least one frame is decodable."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        return VideoMetadata(
            readable=False,
            num_frames=0,
            fps=0.0,
            width=0,
            height=0,
            duration_sec=0.0,
            error="File does not exist or is not a regular file.",
        )
    if path.stat().st_size == 0:
        return VideoMetadata(
            readable=False,
            num_frames=0,
            fps=0.0,
            width=0,
            height=0,
            duration_sec=0.0,
            error="File is empty (0 bytes).",
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return VideoMetadata(
            readable=False,
            num_frames=0,
            fps=0.0,
            width=0,
            height=0,
            duration_sec=0.0,
            error="OpenCV could not open video stream.",
        )

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0 or fps > 240.0:
            fps = 0.0
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            return VideoMetadata(
                readable=False,
                num_frames=0,
                fps=fps,
                width=width,
                height=height,
                duration_sec=0.0,
                error="Video opened but first frame could not be decoded.",
            )

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        num_frames = reported_frames
        if num_frames <= 0:
            # Fallback: count frames sequentially when container header lacks frame count
            count = 1
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                count += 1
            num_frames = count

        effective_fps = fps if fps > 0.0 else 30.0
        duration_sec = float(num_frames / effective_fps) if num_frames > 0 else 0.0
        return VideoMetadata(
            readable=True,
            num_frames=num_frames,
            fps=fps,
            width=width,
            height=height,
            duration_sec=round(duration_sec, 4),
            error=None,
        )
    except Exception as exc:
        return VideoMetadata(
            readable=False,
            num_frames=0,
            fps=0.0,
            width=0,
            height=0,
            duration_sec=0.0,
            error=f"Exception while probing video: {exc}",
        )
    finally:
        cap.release()


def pad_frame_indices(
    indices: list[int],
    target_len: int,
    pad_mode: str = "repeat_last",
) -> list[int]:
    """Pad a non-empty list of frame indices up to target_len."""
    if not indices:
        raise CorruptedVideoError("Cannot pad an empty sequence of frame indices.")
    if len(indices) >= target_len:
        return indices[:target_len]

    result = list(indices)
    if pad_mode == "repeat_last":
        result.extend([indices[-1]] * (target_len - len(indices)))
    elif pad_mode == "loop":
        n = len(indices)
        while len(result) < target_len:
            result.append(indices[len(result) % n])
    elif pad_mode == "reflect":
        if len(indices) == 1:
            result.extend([indices[0]] * (target_len - 1))
        else:
            mirror = indices + indices[-2:0:-1]
            while len(result) < target_len:
                result.append(mirror[len(result) % len(mirror)])
    else:
        raise ValueError(f"Unsupported pad_mode: '{pad_mode}'")
    return result[:target_len]


def sample_frame_indices(
    total_frames: int,
    num_frames: int,
    fps: float = 0.0,
    clip_duration_sec: float | None = None,
    pad_mode: str = "repeat_last",
    temporal_jitter: bool = False,
    start_frame: int = 0,
    end_frame: int | None = None,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Select exact temporal frame indices for a video clip.

    - If the active span exceeds clip_duration_sec (and fps > 0), selects a
      window of clip_duration_sec (random offset when temporal_jitter=True,
      centered window when temporal_jitter=False).
    - If fewer than num_frames are available, pads according to pad_mode.
    """
    if total_frames <= 0:
        raise CorruptedVideoError("Video contains 0 frames.")
    if num_frames <= 0:
        raise ValueError("num_frames must be >= 1.")

    start = max(0, min(start_frame, total_frames - 1))
    end = total_frames if end_frame is None else max(start + 1, min(end_frame, total_frames))
    span = end - start

    # Restrict to a clip_duration_sec window if video span is longer than clip_duration_sec
    if clip_duration_sec is not None and clip_duration_sec > 0 and fps > 0:
        window_frames = max(num_frames, int(round(clip_duration_sec * fps)))
        if span > window_frames:
            if temporal_jitter:
                gen = rng if rng is not None else np.random.default_rng()
                offset = int(gen.integers(0, span - window_frames + 1))
            else:
                offset = (span - window_frames) // 2
            start = start + offset
            end = start + window_frames
            span = end - start

    if span < num_frames:
        base_indices = list(range(start, end))
        return pad_frame_indices(base_indices, target_len=num_frames, pad_mode=pad_mode)

    if num_frames == 1:
        return [start + span // 2]

    if temporal_jitter and span > num_frames:
        gen = rng if rng is not None else np.random.default_rng()
        # Segmented random temporal sampling across the window
        edges = np.linspace(start, end, num=num_frames + 1)
        sampled: list[int] = []
        for i in range(num_frames):
            lo = int(np.floor(edges[i]))
            hi = max(lo + 1, int(np.floor(edges[i + 1])))
            hi = min(hi, end)
            sampled.append(int(gen.integers(lo, hi)))
        return sampled

    lin = np.linspace(start, end - 1, num=num_frames)
    return [int(round(x)) for x in lin]


def _read_frames_at_indices(
    cap: cv2.VideoCapture,
    target_indices: list[int],
    pad_mode: str = "repeat_last",
) -> np.ndarray:
    """Decode only the requested frame indices and return RGB array [T, H, W, 3]."""
    unique_sorted = sorted(set(target_indices))
    decoded: dict[int, np.ndarray] = {}

    if not unique_sorted:
        raise CorruptedVideoError("No frame indices requested.")

    first_idx = unique_sorted[0]
    last_idx = unique_sorted[-1]
    span = last_idx - first_idx + 1

    # Decide between direct sequential decode (accurate across all codecs) vs seeking
    use_seek = span > 120 and len(unique_sorted) < span // 4

    if use_seek:
        for idx in unique_sorted:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                decoded[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        if first_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first_idx)
        current_idx = first_idx
        target_set = set(unique_sorted)
        while current_idx <= last_idx:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            if current_idx in target_set:
                decoded[current_idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            current_idx += 1

    # Fallback: if seeking failed on a non-keyframe codec, rewind and read sequentially
    if not decoded:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        seq_frames: list[np.ndarray] = []
        while len(seq_frames) <= last_idx:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            seq_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not seq_frames:
            raise CorruptedVideoError("Video yielded 0 decodable frames.")
        for idx in unique_sorted:
            clamped = min(idx, len(seq_frames) - 1)
            decoded[idx] = seq_frames[clamped]

    # Map every target index to a valid decoded frame (handling truncated trailers)
    available_sorted = sorted(decoded.keys())
    frames_out: list[np.ndarray] = []
    for idx in target_indices:
        if idx in decoded:
            frames_out.append(decoded[idx])
        else:
            # Find nearest available decoded frame
            nearest = min(available_sorted, key=lambda k: abs(k - idx))
            frames_out.append(decoded[nearest])

    if len(frames_out) < len(target_indices):
        padded_idx = pad_frame_indices(
            list(range(len(frames_out))), len(target_indices), pad_mode=pad_mode
        )
        frames_out = [frames_out[i] for i in padded_idx]

    return np.stack(frames_out, axis=0)


def read_video_clip(
    video_path: str | Path,
    num_frames: int = 16,
    clip_duration_sec: float | None = 2.0,
    pad_mode: str = "repeat_last",
    temporal_jitter: bool = False,
    start_sec: float | None = None,
    end_sec: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Read a clip from a video file lazily and return RGB uint8 array [T, H, W, 3]."""
    path = Path(video_path)
    if not path.exists():
        raise CorruptedVideoError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise CorruptedVideoError(f"Unable to open video file: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0 or fps > 240.0:
            fps = 0.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # If header lacks frame count, decode sequentially up to a safe cap
        if total_frames <= 0:
            all_frames: list[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break
                all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not all_frames:
                raise CorruptedVideoError(f"Video has zero decodable frames: {path}")
            indices = sample_frame_indices(
                total_frames=len(all_frames),
                num_frames=num_frames,
                fps=fps,
                clip_duration_sec=clip_duration_sec if start_sec is None else None,
                pad_mode=pad_mode,
                temporal_jitter=temporal_jitter,
                rng=rng,
            )
            return np.stack([all_frames[i] for i in indices], axis=0)

        effective_fps = fps if fps > 0.0 else 30.0
        start_frame = int(round(start_sec * effective_fps)) if start_sec is not None else 0
        end_frame = int(round(end_sec * effective_fps)) if end_sec is not None else total_frames
        if end_frame <= start_frame:
            end_frame = min(total_frames, start_frame + 1)

        indices = sample_frame_indices(
            total_frames=total_frames,
            num_frames=num_frames,
            fps=fps,
            clip_duration_sec=None if (start_sec is not None or end_sec is not None) else clip_duration_sec,
            pad_mode=pad_mode,
            temporal_jitter=temporal_jitter,
            start_frame=start_frame,
            end_frame=end_frame,
            rng=rng,
        )
        return _read_frames_at_indices(cap, indices, pad_mode=pad_mode)
    except CorruptedVideoError:
        raise
    except Exception as exc:
        raise CorruptedVideoError(f"Failed decoding clip from '{path}': {exc}") from exc
    finally:
        cap.release()


def compute_sliding_windows(
    duration_sec: float,
    window_duration_sec: float,
    stride_sec: float,
) -> list[tuple[float, float]]:
    """Compute (start_sec, end_sec) pairs covering a video of duration_sec."""
    if window_duration_sec <= 0 or stride_sec <= 0:
        raise ValueError("window_duration_sec and stride_sec must be > 0.")
    if duration_sec <= 0:
        return [(0.0, window_duration_sec)]
    if duration_sec <= window_duration_sec:
        return [(0.0, round(duration_sec, 4))]

    windows: list[tuple[float, float]] = []
    start = 0.0
    while start + window_duration_sec <= duration_sec + 1e-6:
        end = min(duration_sec, start + window_duration_sec)
        windows.append((round(start, 4), round(end, 4)))
        start += stride_sec

    # Ensure tail of the video is covered if not already reached
    if windows and windows[-1][1] < duration_sec - 1e-3:
        tail_start = max(0.0, duration_sec - window_duration_sec)
        if abs(tail_start - windows[-1][0]) > 1e-3:
            windows.append((round(tail_start, 4), round(duration_sec, 4)))
    return windows


def iter_sliding_window_clips(
    video_path: str | Path,
    window_duration_sec: float,
    stride_sec: float,
    num_frames: int = 16,
    pad_mode: str = "repeat_last",
) -> Iterator[tuple[int, float, float, np.ndarray]]:
    """Yield (window_index, start_sec, end_sec, frames_rgb[T,H,W,3]) lazily across a video."""
    meta = probe_video(video_path)
    if not meta.readable:
        raise CorruptedVideoError(
            f"Cannot run sliding window inference on unreadable video '{video_path}': {meta.error}"
        )
    windows = compute_sliding_windows(
        duration_sec=meta.duration_sec,
        window_duration_sec=window_duration_sec,
        stride_sec=stride_sec,
    )
    for idx, (start_sec, end_sec) in enumerate(windows):
        clip = read_video_clip(
            video_path=video_path,
            num_frames=num_frames,
            clip_duration_sec=None,
            pad_mode=pad_mode,
            temporal_jitter=False,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        yield idx, start_sec, end_sec, clip
