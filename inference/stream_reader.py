"""Non-blocking background video/camera/RTSP stream reader with bounded ring buffer, NVDEC, & reconnect."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.exceptions import StreamConnectionError
from core.logging import get_logger
from data.video_io import pad_frame_indices
from inference.sasco_mjpeg_capture import SascoMjpegCapture, validate_feed_source
from utils.privacy import redact_stream_url

logger = get_logger(__name__)


def is_ffmpeg_nvdec_available() -> bool:
    """Check whether local FFmpeg binary advertises CUDA/NVDEC hardware acceleration."""
    if shutil.which("ffmpeg") is None:
        return False
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        lines = [line.strip().lower() for line in res.stdout.splitlines()]
        return "cuda" in lines
    except Exception:
        return False


@dataclass
class FramePacket:
    """Timestamped frame stored inside the bounded ring buffer."""

    timestamp: float
    frame_bgr: np.ndarray
    frame_index: int


class ThreadedStreamReader:
    """Capture frames continuously without blocking inference and without unbounded memory growth.

    Supports:
        - Webcam index (int or numeric string like "0")
        - Local video files ("sample.mp4")
        - IP camera RTSP URLs ("rtsp://...")
        - Optional FFmpeg NVDEC hardware decoding (`nvdec_enabled=True`) for RTX GPUs
    """

    def __init__(
        self,
        source: str | int,
        max_buffer_frames: int = 180,
        reconnect_delay_sec: float = 2.0,
        max_reconnect_delay_sec: float = 30.0,
        use_ffmpeg_backend: bool = False,
        nvdec_enabled: bool = False,
        nvdec_hwaccel: str = "cuda",
        pace_file_playback: bool = True,
        loop_file: bool = False,
        source_access_token: str | None = None,
    ) -> None:
        self.raw_source: str | int = self._normalize_source(source)
        if source_access_token is not None:
            validate_feed_source(self.raw_source)
        self._source_access_token = source_access_token
        self.safe_source_label: str = redact_stream_url(self.raw_source)
        self.is_live_stream: bool = self._detect_live_stream(self.raw_source)
        self.max_buffer_frames = max(16, int(max_buffer_frames))
        self.reconnect_delay_sec = max(0.2, float(reconnect_delay_sec))
        self.max_reconnect_delay_sec = max(self.reconnect_delay_sec, float(max_reconnect_delay_sec))
        self.use_ffmpeg_backend = bool(use_ffmpeg_backend)
        self.nvdec_enabled = bool(nvdec_enabled) and source_access_token is None
        self.nvdec_hwaccel = str(nvdec_hwaccel)
        self.pace_file_playback = bool(pace_file_playback)
        self.loop_file = bool(loop_file)

        self._buffer: deque[FramePacket] = deque(maxlen=self.max_buffer_frames)
        self._fps_timestamps: deque[float] = deque(maxlen=60)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._eof_event = threading.Event()
        self._connected_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | SascoMjpegCapture | None = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None

        self._frame_counter = 0
        self._reconnect_count = 0
        self._native_fps = 0.0
        self._frame_size: tuple[int, int] = (0, 0)
        self._active_decoder: str = "opencv"

    @staticmethod
    def _normalize_source(source: str | int) -> str | int:
        if isinstance(source, int):
            return source
        text = str(source).strip()
        if text.isdigit():
            return int(text)
        return text

    @staticmethod
    def _detect_live_stream(source: str | int) -> bool:
        if isinstance(source, int):
            return True
        lower = str(source).lower()
        return lower.startswith(("rtsp://", "rtsps://", "http://", "https://", "udp://", "rtp://"))

    def _open_capture(self) -> cv2.VideoCapture | SascoMjpegCapture:
        if self._source_access_token is not None:
            return SascoMjpegCapture(str(self.raw_source), self._source_access_token)
        if isinstance(self.raw_source, str) and not self.is_live_stream:
            if not Path(self.raw_source).exists():
                raise StreamConnectionError(f"Video source file not found: '{self.safe_source_label}'")

        if self.use_ffmpeg_backend or (isinstance(self.raw_source, str) and self.raw_source.lower().startswith("rtsp")):
            cap = cv2.VideoCapture(self.raw_source, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(self.raw_source)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        return cap

    def _probe_dimensions_for_nvdec(self) -> tuple[int, int, float] | None:
        cap = self._open_capture()
        if not cap.isOpened():
            cap.release()
            return None
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if w <= 0 or h <= 0:
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
            if not np.isfinite(fps) or fps <= 0.0 or fps > 240.0:
                fps = 25.0
            if w > 0 and h > 0:
                return w, h, fps
            return None
        finally:
            cap.release()

    def _run_nvdec_session(self) -> bool:
        """Decode frames using FFmpeg NVDEC hardware acceleration; returns True if stream ended cleanly."""
        if isinstance(self.raw_source, int):
            return False  # DirectShow webcams use OpenCV
        if not is_ffmpeg_nvdec_available():
            logger.warning(
                "NVDEC requested for '%s', but FFmpeg CUDA hwaccel is unavailable; falling back to OpenCV decode.",
                self.safe_source_label,
            )
            return False

        dims = self._probe_dimensions_for_nvdec()
        if dims is None:
            return False
        width, height, fps = dims
        self._native_fps = fps
        frame_bytes = width * height * 3

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            self.nvdec_hwaccel,
        ]
        if isinstance(self.raw_source, str) and self.raw_source.lower().startswith("rtsp"):
            cmd.extend(["-rtsp_transport", "tcp"])
        cmd.extend(
            [
                "-i",
                str(self.raw_source),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ]
        )

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=frame_bytes * 2,
        )
        self._ffmpeg_proc = proc
        self._active_decoder = f"ffmpeg_nvdec({self.nvdec_hwaccel})"
        frame_interval = (1.0 / fps) if (not self.is_live_stream and self.pace_file_playback) else 0.0
        got_any_frame = False

        try:
            assert proc.stdout is not None
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                if not got_any_frame:
                    got_any_frame = True
                    self._connected_event.set()
                    logger.info(
                        "Connected to '%s' using NVDEC hardware decode (%dx%d @ %.1f FPS).",
                        self.safe_source_label,
                        width,
                        height,
                        fps,
                    )
                now = time.monotonic()
                with self._lock:
                    self._frame_counter += 1
                    self._frame_size = (width, height)
                    self._buffer.append(
                        FramePacket(timestamp=now, frame_bgr=frame, frame_index=self._frame_counter)
                    )
                    self._fps_timestamps.append(now)

                if frame_interval > 0.0:
                    sleep_time = frame_interval - (time.monotonic() - t0)
                    if sleep_time > 0.0:
                        self._stop_event.wait(sleep_time)
        finally:
            self._terminate_ffmpeg_proc()

        return got_any_frame

    def _terminate_ffmpeg_proc(self) -> None:
        proc = self._ffmpeg_proc
        self._ffmpeg_proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        except Exception:
            pass

    def start(self, initial_connect_timeout_sec: float = 10.0) -> None:
        """Start the non-blocking capture thread and wait briefly for initial connection."""
        if self._thread is not None and self._thread.is_alive():
            return

        if not self.is_live_stream:
            test_cap = self._open_capture()
            if not test_cap.isOpened():
                test_cap.release()
                raise StreamConnectionError(
                    f"Unable to open local video stream: '{self.safe_source_label}'."
                )
            test_cap.release()

        self._stop_event.clear()
        self._eof_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="StreamReaderThread",
            daemon=True,
        )
        self._thread.start()

        deadline = time.monotonic() + initial_connect_timeout_sec
        while time.monotonic() < deadline:
            if self._connected_event.is_set() or self._eof_event.is_set():
                return
            if not self._thread.is_alive():
                break
            time.sleep(0.05)

        if not self._connected_event.is_set() and not self._eof_event.is_set():
            self.stop()
            raise StreamConnectionError(
                f"Timed out after {initial_connect_timeout_sec:.1f}s connecting to stream "
                f"'{self.safe_source_label}'."
            )

    def _capture_loop(self) -> None:
        backoff = self.reconnect_delay_sec

        while not self._stop_event.is_set():
            # Optional NVDEC hardware decoding path
            if self.nvdec_enabled and not isinstance(self.raw_source, int):
                nvdec_ok = self._run_nvdec_session()
                if self._stop_event.is_set():
                    return
                if nvdec_ok:
                    if not self.is_live_stream:
                        if self.loop_file:
                            continue
                        self._eof_event.set()
                        return
                    self._reconnect_count += 1
                    logger.warning(
                        "NVDEC stream '%s' ended; reconnecting in %.1fs...",
                        self.safe_source_label,
                        backoff,
                    )
                    if self._stop_event.wait(backoff):
                        return
                    backoff = min(self.max_reconnect_delay_sec, backoff * 1.5)
                    continue
                logger.warning(
                    "NVDEC decode did not yield frames for '%s' (codec may not be NVDEC-supported); "
                    "falling back to OpenCV software decode.",
                    self.safe_source_label,
                )

            cap = self._open_capture()
            if not cap.isOpened():
                cap.release()
                if not self.is_live_stream:
                    logger.error("Could not open local stream '%s'. Stopping reader.", self.safe_source_label)
                    self._eof_event.set()
                    return
                self._reconnect_count += 1
                logger.warning(
                    "Stream '%s' disconnected/unavailable (attempt #%d). Retrying in %.1fs...",
                    self.safe_source_label,
                    self._reconnect_count,
                    backoff,
                )
                if self._stop_event.wait(backoff):
                    return
                backoff = min(self.max_reconnect_delay_sec, backoff * 1.5)
                continue

            self._cap = cap
            if isinstance(cap, SascoMjpegCapture):
                self._active_decoder = "mjpeg"
            else:
                self._active_decoder = "opencv_ffmpeg" if self.use_ffmpeg_backend else "opencv"
            backoff = self.reconnect_delay_sec
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self._native_fps = fps if (np.isfinite(fps) and 0.0 < fps <= 240.0) else 25.0
            self._connected_event.set()
            logger.info(
                "Connected to stream '%s' (reported FPS=%.1f, live=%s, decoder=%s).",
                self.safe_source_label,
                self._native_fps,
                self.is_live_stream,
                self._active_decoder,
            )

            frame_interval = (1.0 / self._native_fps) if (not self.is_live_stream and self.pace_file_playback) else 0.0

            try:
                while not self._stop_event.is_set():
                    t_loop_start = time.monotonic()
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        if not self.is_live_stream:
                            if self.loop_file and isinstance(cap, cv2.VideoCapture):
                                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                continue
                            self._eof_event.set()
                            return
                        logger.warning("Lost frame from live stream '%s'; reconnecting...", self.safe_source_label)
                        break

                    now = time.monotonic()
                    with self._lock:
                        self._frame_counter += 1
                        self._frame_size = (frame.shape[1], frame.shape[0])
                        self._buffer.append(
                            FramePacket(timestamp=now, frame_bgr=frame, frame_index=self._frame_counter)
                        )
                        self._fps_timestamps.append(now)

                    if frame_interval > 0.0:
                        elapsed = time.monotonic() - t_loop_start
                        sleep_time = frame_interval - elapsed
                        if sleep_time > 0.0:
                            self._stop_event.wait(sleep_time)
            finally:
                cap.release()
                self._cap = None

            if not self.is_live_stream:
                self._eof_event.set()
                return

    @property
    def active_decoder(self) -> str:
        return self._active_decoder

    @property
    def is_eof(self) -> bool:
        return self._eof_event.is_set()

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    @property
    def buffer_length(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def frame_size(self) -> tuple[int, int]:
        with self._lock:
            return self._frame_size

    def get_measured_fps(self) -> float:
        with self._lock:
            if len(self._fps_timestamps) < 2:
                return 0.0
            span = self._fps_timestamps[-1] - self._fps_timestamps[0]
            if span <= 1e-6:
                return 0.0
            return (len(self._fps_timestamps) - 1) / span

    def get_latest_frame(self) -> FramePacket | None:
        with self._lock:
            if not self._buffer:
                return None
            pkt = self._buffer[-1]
            return FramePacket(
                timestamp=pkt.timestamp,
                frame_bgr=pkt.frame_bgr.copy(),
                frame_index=pkt.frame_index,
            )

    def get_recent_tracking_frames(
        self,
        after_frame_index: int,
        *,
        sample_interval_sec: float,
        max_age_sec: float,
        max_samples: int,
    ) -> list[FramePacket]:
        """Return a bounded sample of unprocessed frames in capture order."""
        with self._lock:
            if not self._buffer or self._buffer[-1].frame_index <= after_frame_index:
                return []
            newest = self._buffer[-1]
            selected = [newest]
            oldest_allowed = newest.timestamp - max_age_sec
            if after_frame_index >= 0 and max_samples > 1:
                for packet in reversed(self._buffer):
                    if packet.frame_index <= after_frame_index:
                        break
                    if packet.timestamp < oldest_allowed:
                        break
                    if selected[-1].timestamp - packet.timestamp >= sample_interval_sec:
                        selected.append(packet)
            if len(selected) > max_samples:
                last_index = len(selected) - 1
                selected = [selected[round(i * last_index / (max_samples - 1))] for i in range(max_samples)]
        return [FramePacket(p.timestamp, p.frame_bgr.copy(), p.frame_index) for p in reversed(selected)]

    def sample_time_window(
        self,
        window_duration_sec: float,
        num_frames: int,
        pad_mode: str = "repeat_last",
        *,
        end_frame_index: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], float, float] | None:
        """Sample num_frames RGB frames spanning the most recent window_duration_sec."""
        with self._lock:
            candidates = [pkt for pkt in self._buffer if end_frame_index is None or pkt.frame_index <= end_frame_index]
            if not candidates:
                return None
            latest_ts = candidates[-1].timestamp
            cutoff_ts = latest_ts - float(window_duration_sec)
            selected_packets = [pkt for pkt in candidates if pkt.timestamp >= cutoff_ts]

        start_ts = selected_packets[0].timestamp
        end_ts = selected_packets[-1].timestamp
        raw_bgr_frames = [pkt.frame_bgr for pkt in selected_packets]

        n_avail = len(selected_packets)
        if n_avail < num_frames:
            indices = pad_frame_indices(list(range(n_avail)), target_len=num_frames, pad_mode=pad_mode)
        else:
            timestamps = np.array([pkt.timestamp for pkt in selected_packets], dtype=np.float64)
            if timestamps[-1] - timestamps[0] > 1e-4:
                target_times = np.linspace(timestamps[0], timestamps[-1], num=num_frames)
                indices = [int(np.argmin(np.abs(timestamps - t))) for t in target_times]
            else:
                lin = np.linspace(0, n_avail - 1, num=num_frames)
                indices = [int(round(i)) for i in lin]

        rgb_frames = [
            cv2.cvtColor(selected_packets[i].frame_bgr, cv2.COLOR_BGR2RGB) for i in indices
        ]
        clip_rgb = np.stack(rgb_frames, axis=0)
        return clip_rgb, raw_bgr_frames, start_ts, end_ts

    def stop(self) -> None:
        """Stop capture thread and release camera/FFmpeg NVDEC handles cleanly."""
        self._stop_event.set()
        self._terminate_ffmpeg_proc()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def __enter__(self) -> ThreadedStreamReader:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
