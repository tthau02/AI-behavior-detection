"""Realtime behavior inference engine for webcam, local streams, and IP RTSP cameras."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from core.config import AppConfig, RealtimeConfig
from core.device import amp_autocast, resolve_device
from core.logging import get_logger
from inference.postprocess import AlertEvent, EventDetector, PredictionSmoother
from inference.stream_reader import ThreadedStreamReader
from models.checkpoint import load_model_for_inference
from utils.io import ensure_dir
from utils.privacy import redact_stream_url

logger = get_logger(__name__)


@dataclass
class RealtimeSessionSummary:
    """Summary metrics recorded after a realtime inference session completes."""

    source: str
    device: str
    total_inferences: int
    events_triggered: int
    events: list[dict[str, Any]]
    avg_inference_latency_ms: float
    avg_camera_fps: float
    duration_sec: float
    reconnect_count: int
    events_log_path: Path | None


class RealtimeDetector:
    """Non-blocking realtime behavior detector running strictly in read-only inference mode.

    - Never updates model weights during runtime.
    - Separates frame capture thread from inference scheduling so capture never blocks.
    - Uses time-based sliding windows independent of camera FPS.
    - Applies temporal smoothing, minimum consecutive detections, and event cooldown.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        realtime_config: RealtimeConfig | None = None,
        events_dir: str | Path = "outputs/events",
        device_override: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.rt_cfg = realtime_config or RealtimeConfig()
        self.events_dir = ensure_dir(events_dir)
        requested_device = device_override if device_override is not None else self.rt_cfg.device
        self.device = resolve_device(requested_device)
        self.bundle = load_model_for_inference(self.checkpoint_path, device=self.device)
        self.bundle.model.eval()

        # Freeze parameters defensively to guarantee weights are never modified
        for p in self.bundle.model.parameters():
            p.requires_grad_(False)

        self.smoother = PredictionSmoother(
            classes=self.bundle.class_mapping.classes,
            window_size=self.rt_cfg.smoothing_window,
            method=self.rt_cfg.smoothing_method,
            confidence_threshold=self.rt_cfg.confidence_threshold,
            uncertain_label=self.rt_cfg.uncertain_label,
        )
        self.event_detector = EventDetector(
            alert_classes=self.rt_cfg.alert_classes,
            min_consecutive_detections=self.rt_cfg.min_consecutive_detections,
            cooldown_sec=self.rt_cfg.event_cooldown_sec,
        )

    def _infer_clip(self, clip_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        tensor = self.bundle.preprocessor(clip_rgb).unsqueeze(0)
        tensor = tensor.to(self.device, non_blocking=(self.device.type == "cuda"))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        with torch.inference_mode():
            with amp_autocast(device=self.device, enabled=self.rt_cfg.amp_enabled, dtype_name="float16"):
                logits = self.bundle.model(tensor)
                probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return probs, latency_ms

    def _save_event_clip(self, frames_bgr: list[np.ndarray], event: AlertEvent) -> Path | None:
        if not frames_bgr:
            return None
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        clip_path = self.events_dir / f"{event.event_id}_{ts_tag}.mp4"
        h, w = frames_bgr[0].shape[:2]
        fps = max(5.0, float(self.rt_cfg.event_clip_fps))

        writer = None
        for code in ("mp4v", "MJPG", "XVID"):
            candidate = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*code), fps, (w, h))
            if candidate.isOpened():
                writer = candidate
                break
            candidate.release()
        if writer is None:
            logger.warning("Could not open VideoWriter to save event clip '%s'.", clip_path)
            return None

        try:
            for frame in frames_bgr:
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h))
                writer.write(frame)
        finally:
            writer.release()
        return clip_path

    def _append_event_log(self, event: AlertEvent, log_path: Path) -> None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

    @staticmethod
    def _draw_hud(
        frame: np.ndarray,
        label: str,
        confidence: float,
        is_uncertain: bool,
        camera_fps: float,
        latency_ms: float,
        alert_active: bool,
        safe_source: str,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        overlay = canvas.copy()
        banner_h = min(96, max(64, h // 4))
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

        if alert_active:
            color = (30, 30, 245)
        elif is_uncertain:
            color = (0, 215, 255)
        else:
            color = (80, 225, 80)

        scale = max(0.45, min(0.72, w / 900.0))
        status_text = f"State: {label.upper()} ({confidence:.2f})"
        if alert_active:
            status_text += " [ALERT - VERIFY]"
        perf_text = f"Cam FPS: {camera_fps:.1f} | Latency: {latency_ms:.1f}ms | Source: {safe_source}"
        cv2.putText(canvas, status_text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            perf_text,
            (10, min(banner_h - 12, 54)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.36, scale * 0.7),
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def run(
        self,
        source: str | int,
        display: bool | None = None,
        max_duration_sec: float | None = None,
        max_inferences: int | None = None,
        save_event_clips: bool | None = None,
        pace_file_playback: bool = True,
    ) -> RealtimeSessionSummary:
        """Run realtime inference loop until user quits, EOF (file), or configured limit."""
        safe_source = redact_stream_url(source)
        show_ui = self.rt_cfg.display_window if display is None else bool(display)
        record_clips = (
            self.rt_cfg.save_event_clips if save_event_clips is None else bool(save_event_clips)
        )
        events_log_path = self.events_dir / "realtime_events.jsonl"
        prep = self.bundle.preprocessor.preprocessing

        self.smoother.reset()
        self.event_detector.reset()

        reader = ThreadedStreamReader(
            source=source,
            max_buffer_frames=self.rt_cfg.max_buffer_frames,
            reconnect_delay_sec=self.rt_cfg.reconnect_delay_sec,
            max_reconnect_delay_sec=self.rt_cfg.max_reconnect_delay_sec,
            use_ffmpeg_backend=self.rt_cfg.use_ffmpeg_backend,
            pace_file_playback=pace_file_playback,
        )

        logger.info(
            "Starting realtime inference on '%s' (device=%s, window=%.1fs, interval=%.2fs, smoothing=%d).",
            safe_source,
            self.device,
            self.rt_cfg.clip_duration_sec,
            self.rt_cfg.inference_interval_sec,
            self.rt_cfg.smoothing_window,
        )

        session_start = time.monotonic()
        last_infer_ts = 0.0
        current_label = self.rt_cfg.uncertain_label
        current_conf = 0.0
        current_uncertain = True
        current_latency_ms = 0.0
        alert_banner_until = 0.0

        latencies: list[float] = []
        fps_samples: list[float] = []
        events_out: list[dict[str, Any]] = []

        reader.start()
        try:
            while True:
                now = time.monotonic()
                elapsed = now - session_start
                if max_duration_sec is not None and elapsed >= max_duration_sec:
                    break
                if max_inferences is not None and len(latencies) >= max_inferences:
                    break

                # Run scheduled inference without blocking capture thread
                if (now - last_infer_ts) >= self.rt_cfg.inference_interval_sec:
                    sampled = reader.sample_time_window(
                        window_duration_sec=self.rt_cfg.clip_duration_sec,
                        num_frames=prep.num_frames,
                        pad_mode=prep.pad_mode,
                    )
                    if sampled is not None:
                        clip_rgb, window_bgr_frames, _, _ = sampled
                        probs, latency_ms = self._infer_clip(clip_rgb)
                        last_infer_ts = time.monotonic()
                        latencies.append(latency_ms)

                        (
                            pred_lbl,
                            _,
                            conf,
                            is_unc,
                            prob_dict,
                        ) = self.smoother.update(probs)
                        current_label = pred_lbl
                        current_conf = conf
                        current_uncertain = is_unc
                        current_latency_ms = latency_ms

                        cam_fps = reader.get_measured_fps()
                        if cam_fps > 0:
                            fps_samples.append(cam_fps)

                        event = self.event_detector.evaluate(
                            predicted_label=pred_lbl,
                            confidence=conf,
                            probabilities=prob_dict,
                            timestamp_sec=last_infer_ts,
                            source=safe_source,
                        )
                        if event is not None:
                            alert_banner_until = last_infer_ts + 3.0
                            if record_clips:
                                clip_file = self._save_event_clip(window_bgr_frames, event)
                                event.clip_path = str(clip_file) if clip_file is not None else None
                            self._append_event_log(event, events_log_path)
                            events_out.append(event.to_dict())
                            logger.warning(
                                "EVENT [%s] label=%s score=%.3f consecutive=%d source=%s clip=%s",
                                event.event_id,
                                event.label,
                                event.confidence,
                                event.consecutive_count,
                                safe_source,
                                event.clip_path or "disabled",
                            )

                if show_ui:
                    latest = reader.get_latest_frame()
                    if latest is not None:
                        hud = self._draw_hud(
                            frame=latest.frame_bgr,
                            label=current_label,
                            confidence=current_conf,
                            is_uncertain=current_uncertain,
                            camera_fps=reader.get_measured_fps(),
                            latency_ms=current_latency_ms,
                            alert_active=(time.monotonic() < alert_banner_until),
                            safe_source=safe_source,
                        )
                        cv2.imshow(self.rt_cfg.window_title, hud)
                    key = cv2.waitKey(15) & 0xFF
                    if key in (ord("q"), 27):
                        logger.info("Quit key pressed; stopping realtime inference.")
                        break
                else:
                    time.sleep(0.02)

                if reader.is_eof and reader.buffer_length > 0 and len(latencies) > 0:
                    # Local video reached EOF and at least one inference completed
                    break
                if reader.is_eof and reader.buffer_length == 0:
                    break

        except KeyboardInterrupt:
            logger.info("Realtime inference interrupted by Ctrl+C; cleaning up resources.")
        finally:
            reader.stop()
            if show_ui:
                cv2.destroyAllWindows()
            gc.collect()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        total_duration = time.monotonic() - session_start
        return RealtimeSessionSummary(
            source=safe_source,
            device=str(self.device),
            total_inferences=len(latencies),
            events_triggered=len(events_out),
            events=events_out,
            avg_inference_latency_ms=round(float(np.mean(latencies)), 3) if latencies else 0.0,
            avg_camera_fps=round(float(np.mean(fps_samples)), 2) if fps_samples else 0.0,
            duration_sec=round(total_duration, 3),
            reconnect_count=reader.reconnect_count,
            events_log_path=events_log_path if events_out else None,
        )


def build_realtime_detector_from_config(
    checkpoint_path: str | Path,
    config: AppConfig,
    device_override: str | None = None,
) -> RealtimeDetector:
    """Create a RealtimeDetector directly from AppConfig."""
    return RealtimeDetector(
        checkpoint_path=checkpoint_path,
        realtime_config=config.realtime,
        events_dir=config.paths.events_dir,
        device_override=device_override,
    )
