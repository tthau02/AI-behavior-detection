"""Realtime behavior inference engine supporting accelerators, calibration, ROI tracking, & NVDEC."""

from __future__ import annotations

import gc
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core.config import AppConfig, DetectionTrackingConfig, RealtimeConfig
from core.logging import get_logger
from inference.accelerators import BaseInferenceRunner, PyTorchBehaviorRunner, create_inference_runner
from inference.postprocess import AlertEvent, EventDetector, PredictionSmoother
from inference.stream_reader import ThreadedStreamReader
from tracking.roi import InteractionROICropper, draw_tracking_overlay
from utils.io import ensure_dir
from utils.privacy import redact_stream_url

logger = get_logger(__name__)


@dataclass
class RealtimeSessionSummary:
    """Summary metrics recorded after a realtime inference session completes."""

    source: str
    device: str
    backend: str
    decoder: str
    roi_tracking_enabled: bool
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

    Phase 2 enhancements:
      - Pluggable accelerators: PyTorch CUDA FP16, ONNX Runtime CUDA/CPU, TensorRT FP16.
      - Automatic checkpoint Temperature Scaling calibration.
      - Optional YOLO + ByteTrack interaction cluster ROI cropping.
      - Optional FFmpeg NVDEC hardware decoding for RTX GPUs.
      - Optional event callback hook for EventBus / WebSocket / gRPC / Multi-camera orchestrator.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        realtime_config: RealtimeConfig | None = None,
        events_dir: str | Path = "outputs/events",
        device_override: str | None = None,
        backend: str = "pytorch",
        onnx_path: str | Path | None = None,
        tensorrt_engine_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        runner: BaseInferenceRunner | None = None,
        detection_config: DetectionTrackingConfig | None = None,
        roi_cropper: InteractionROICropper | None = None,
        nvdec_enabled: bool = False,
        on_event: Callable[[AlertEvent], None] | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else Path(onnx_path or "")
        self.rt_cfg = realtime_config or RealtimeConfig()
        self.events_dir = ensure_dir(events_dir)
        self.nvdec_enabled = bool(nvdec_enabled)
        self.on_event = on_event

        requested_device = device_override if device_override is not None else self.rt_cfg.device
        if runner is not None:
            self.runner = runner
            self._owns_runner = False
        else:
            self.runner = create_inference_runner(
                backend=backend,
                checkpoint_path=checkpoint_path,
                onnx_path=onnx_path,
                tensorrt_engine_path=tensorrt_engine_path,
                metadata_path=metadata_path,
                device=requested_device,
                amp_enabled=self.rt_cfg.amp_enabled,
                cpu_threads=self.rt_cfg.cpu_threads,
            )
            self._owns_runner = True

        self.bundle = self.runner.bundle if isinstance(self.runner, PyTorchBehaviorRunner) else None
        self.device = self.runner.device if isinstance(self.runner, PyTorchBehaviorRunner) else self.runner.device_label

        self.roi_cropper = roi_cropper
        if self.roi_cropper is None and detection_config is not None and detection_config.enabled:
            self.roi_cropper = InteractionROICropper(config=detection_config)

        effective_threshold = (
            self.runner.recommended_threshold
            if (self.runner.recommended_threshold is not None and self.rt_cfg.confidence_threshold == 0.65)
            else self.rt_cfg.confidence_threshold
        )
        self.smoother = PredictionSmoother(
            classes=self.runner.class_mapping.classes,
            window_size=self.rt_cfg.smoothing_window,
            method=self.rt_cfg.smoothing_method,
            confidence_threshold=effective_threshold,
            uncertain_label=self.rt_cfg.uncertain_label,
            ema_alpha=self.rt_cfg.ema_alpha,
        )
        self.event_detector = EventDetector(
            alert_classes=self.rt_cfg.alert_classes,
            min_consecutive_detections=self.rt_cfg.min_consecutive_detections,
            cooldown_sec=self.rt_cfg.event_cooldown_sec,
        )

    @staticmethod
    def _estimate_clip_motion(clip_rgb: np.ndarray) -> float:
        """Fast mean absolute pixel motion score (~0.3ms on CPU) to skip completely static clips."""
        if len(clip_rgb) < 2:
            return 0.0
        indices = sorted({0, len(clip_rgb) // 2, len(clip_rgb) - 1})
        small = [
            cv2.resize(cv2.cvtColor(clip_rgb[i], cv2.COLOR_RGB2GRAY), (64, 48))
            for i in indices
        ]
        diffs = [float(np.mean(cv2.absdiff(small[i], small[i + 1]))) for i in range(len(small) - 1)]
        return max(diffs) if diffs else 0.0

    def _infer_clip(self, clip_rgb: np.ndarray) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
        motion_thresh = float(getattr(self.rt_cfg, "motion_gate_threshold", 0.0))
        if motion_thresh > 0.0 and self._estimate_clip_motion(clip_rgb) < motion_thresh:
            classes = self.runner.class_mapping.classes
            probs = np.zeros(len(classes), dtype=np.float32)
            normal_idx = classes.index("normal") if "normal" in classes else 0
            probs[normal_idx] = 1.0
            return probs, 0.2, []

        if self.roi_cropper is not None:
            rois, _ = self.roi_cropper.extract_clip_rois(clip_rgb, reset_tracker=True)
            batch = np.stack([self.runner.preprocessor(r.clip_rgb).numpy() for r in rois], axis=0)
            t0 = time.perf_counter()
            probs_batch = self.runner.predict_proba(batch)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            classes = self.runner.class_mapping.classes
            alert_indices = [
                classes.index(c) for c in self.rt_cfg.alert_classes if c in classes
            ]
            # Pick ROI with strongest alert probability, else highest top-1 confidence
            if alert_indices:
                best_idx = int(np.argmax(np.max(probs_batch[:, alert_indices], axis=1)))
            else:
                best_idx = int(np.argmax(np.max(probs_batch, axis=1)))

            roi_anns: list[dict[str, Any]] = []
            for roi, probs in zip(rois, probs_batch):
                top_i = int(np.argmax(probs))
                conf = float(probs[top_i])
                is_unc = conf < self.rt_cfg.confidence_threshold
                roi_anns.append(
                    {
                        **roi.to_metadata(),
                        "predicted_label": self.rt_cfg.uncertain_label if is_unc else classes[top_i],
                        "confidence": round(conf, 4),
                        "is_uncertain": is_unc,
                    }
                )
            return probs_batch[best_idx], latency_ms, roi_anns

        tensor = self.runner.preprocessor(clip_rgb).unsqueeze(0).numpy()
        t0 = time.perf_counter()
        probs = self.runner.predict_proba(tensor)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return probs, latency_ms, []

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
        backend: str,
        roi_annotations: list[dict[str, Any]] | None = None,
    ) -> np.ndarray:
        canvas = (
            draw_tracking_overlay(frame, roi_annotations=roi_annotations)
            if roi_annotations
            else frame.copy()
        )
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
        perf_text = f"FPS: {camera_fps:.1f} | {latency_ms:.1f}ms ({backend}) | {safe_source}"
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
        stop_event: Any | None = None,
    ) -> RealtimeSessionSummary:
        """Run realtime inference loop until user quits, stop_event is set, EOF, or limit."""
        safe_source = redact_stream_url(source)
        show_ui = self.rt_cfg.display_window if display is None else bool(display)
        record_clips = (
            self.rt_cfg.save_event_clips if save_event_clips is None else bool(save_event_clips)
        )
        events_log_path = self.events_dir / "realtime_events.jsonl"
        prep = self.runner.preprocessor.preprocessing

        self.smoother.reset()
        self.event_detector.reset()

        reader = ThreadedStreamReader(
            source=source,
            max_buffer_frames=self.rt_cfg.max_buffer_frames,
            reconnect_delay_sec=self.rt_cfg.reconnect_delay_sec,
            max_reconnect_delay_sec=self.rt_cfg.max_reconnect_delay_sec,
            use_ffmpeg_backend=self.rt_cfg.use_ffmpeg_backend,
            nvdec_enabled=self.nvdec_enabled,
            pace_file_playback=pace_file_playback,
        )

        logger.info(
            "Starting realtime inference on '%s' (backend=%s, device=%s, nvdec=%s, roi=%s).",
            safe_source,
            self.runner.backend_name,
            self.runner.device_label,
            self.nvdec_enabled,
            self.roi_cropper is not None,
        )

        session_start = time.monotonic()
        last_infer_ts = 0.0
        current_label = self.rt_cfg.uncertain_label
        current_conf = 0.0
        current_uncertain = True
        current_latency_ms = 0.0
        current_rois: list[dict[str, Any]] = []
        alert_banner_until = 0.0

        latencies: list[float] = []
        fps_samples: list[float] = []
        events_out: list[dict[str, Any]] = []
        state_lock = threading.Lock()
        use_async = bool(getattr(self.rt_cfg, "async_inference", False)) and show_ui
        worker_stop = threading.Event()
        infer_thread: threading.Thread | None = None

        def _process_one_window() -> bool:
            nonlocal last_infer_ts, current_label, current_conf, current_uncertain
            nonlocal current_latency_ms, current_rois, alert_banner_until
            sampled = reader.sample_time_window(
                window_duration_sec=self.rt_cfg.clip_duration_sec,
                num_frames=prep.num_frames,
                pad_mode=prep.pad_mode,
            )
            if sampled is None:
                return False
            clip_rgb, window_bgr_frames, _, _ = sampled
            probs, latency_ms, roi_anns = self._infer_clip(clip_rgb)
            done_ts = time.monotonic()
            pred_lbl, _, conf, is_unc, prob_dict = self.smoother.update(probs)
            cam_fps = reader.get_measured_fps()
            event = self.event_detector.evaluate(
                predicted_label=pred_lbl,
                confidence=conf,
                probabilities=prob_dict,
                timestamp_sec=done_ts,
                source=safe_source,
            )
            with state_lock:
                last_infer_ts = done_ts
                latencies.append(latency_ms)
                current_label = pred_lbl
                current_conf = conf
                current_uncertain = is_unc
                current_latency_ms = latency_ms
                current_rois = roi_anns
                if cam_fps > 0:
                    fps_samples.append(cam_fps)
                if event is not None:
                    alert_banner_until = done_ts + 3.0
                    if record_clips:
                        clip_file = self._save_event_clip(window_bgr_frames, event)
                        event.clip_path = str(clip_file) if clip_file is not None else None
                    self._append_event_log(event, events_log_path)
                    events_out.append(event.to_dict())
            if event is not None:
                if self.on_event is not None:
                    try:
                        self.on_event(event)
                    except Exception as cb_exc:
                        logger.warning("Event callback failed: %s", cb_exc)
                logger.warning(
                    "EVENT [%s] label=%s score=%.3f consecutive=%d source=%s clip=%s",
                    event.event_id,
                    event.label,
                    event.confidence,
                    event.consecutive_count,
                    safe_source,
                    event.clip_path or "disabled",
                )
            return True

        def _async_worker() -> None:
            while not worker_stop.is_set():
                if stop_event is not None and stop_event.is_set():
                    break
                now_w = time.monotonic()
                with state_lock:
                    since_last = now_w - last_infer_ts
                    count_done = len(latencies)
                if max_inferences is not None and count_done >= max_inferences:
                    break
                if since_last >= self.rt_cfg.inference_interval_sec:
                    _process_one_window()
                else:
                    worker_stop.wait(0.02)

        reader.start()
        if use_async:
            infer_thread = threading.Thread(
                target=_async_worker, name="RealtimeAsyncInferThread", daemon=True
            )
            infer_thread.start()
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                now = time.monotonic()
                elapsed = now - session_start
                if max_duration_sec is not None and elapsed >= max_duration_sec:
                    break
                with state_lock:
                    done_count = len(latencies)
                if max_inferences is not None and done_count >= max_inferences:
                    break

                if not use_async and (now - last_infer_ts) >= self.rt_cfg.inference_interval_sec:
                    _process_one_window()

                if show_ui:
                    latest = reader.get_latest_frame()
                    if latest is not None:
                        with state_lock:
                            lbl_snap = current_label
                            conf_snap = current_conf
                            unc_snap = current_uncertain
                            lat_snap = current_latency_ms
                            rois_snap = list(current_rois)
                            banner_snap = alert_banner_until
                        hud = self._draw_hud(
                            frame=latest.frame_bgr,
                            label=lbl_snap,
                            confidence=conf_snap,
                            is_uncertain=unc_snap,
                            camera_fps=reader.get_measured_fps(),
                            latency_ms=lat_snap,
                            alert_active=(time.monotonic() < banner_snap),
                            safe_source=safe_source,
                            backend=self.runner.backend_name,
                            roi_annotations=rois_snap,
                        )
                        cv2.imshow(self.rt_cfg.window_title, hud)
                    key = cv2.waitKey(15) & 0xFF
                    if key in (ord("q"), 27):
                        logger.info("Quit key pressed; stopping realtime inference.")
                        break
                else:
                    time.sleep(0.02)

                with state_lock:
                    done_count = len(latencies)
                if reader.is_eof and reader.buffer_length > 0 and done_count > 0:
                    break
                if reader.is_eof and reader.buffer_length == 0:
                    break

        except KeyboardInterrupt:
            logger.info("Realtime inference interrupted by Ctrl+C; cleaning up resources.")
        finally:
            worker_stop.set()
            if infer_thread is not None and infer_thread.is_alive():
                infer_thread.join(timeout=3.0)
            active_decoder = reader.active_decoder
            reader.stop()
            if show_ui:
                cv2.destroyAllWindows()
            if self._owns_runner:
                self.runner.close()
            gc.collect()

        total_duration = time.monotonic() - session_start
        return RealtimeSessionSummary(
            source=safe_source,
            device=self.runner.device_label,
            backend=self.runner.backend_name,
            decoder=active_decoder,
            roi_tracking_enabled=self.roi_cropper is not None,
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
    """Create a RealtimeDetector directly from AppConfig (Phase 1 & Phase 2)."""
    return RealtimeDetector(
        checkpoint_path=checkpoint_path,
        realtime_config=config.realtime,
        events_dir=config.paths.events_dir,
        device_override=device_override,
        backend=config.acceleration.backend,
        onnx_path=config.acceleration.onnx_path,
        tensorrt_engine_path=config.acceleration.tensorrt_engine_path,
        detection_config=config.detection if config.detection.enabled else None,
        nvdec_enabled=config.acceleration.nvdec_enabled,
    )
