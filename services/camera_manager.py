"""Multi-camera RTSP/NVDEC orchestrator sharing a single GPU inference runner cleanly."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.config import AppConfig, DetectionTrackingConfig
from core.exceptions import ServiceError
from core.logging import get_logger
from inference.accelerators import BaseInferenceRunner
from inference.postprocess import EventDetector, PredictionSmoother
from inference.stream_reader import ThreadedStreamReader
from services.event_bus import EventPublisher, InMemoryEventBus
from tracking.roi import InteractionROICropper
from utils.privacy import redact_stream_url

logger = get_logger(__name__)


@dataclass
class CameraSpec:
    """Configuration for a single camera stream managed by MultiCameraOrchestrator."""

    camera_id: str
    source: str | int
    nvdec_enabled: bool = False
    roi_tracking_enabled: bool = False
    detector_backend: str = "yolo"
    inference_interval_sec: float = 0.5
    clip_duration_sec: float = 2.0
    confidence_threshold: float | None = None
    smoothing_window: int = 3
    min_consecutive_detections: int = 2
    event_cooldown_sec: float = 10.0
    alert_classes: list[str] | None = None
    pace_file_playback: bool = True
    loop_file: bool = False


@dataclass
class CameraRuntimeStatus:
    """Live telemetry snapshot for a camera (safe for REST/gRPC/Dashboard; credentials redacted)."""

    camera_id: str
    source: str
    running: bool
    decoder: str
    backend: str
    roi_tracking_enabled: bool
    camera_fps: float
    last_label: str
    last_confidence: float
    last_latency_ms: float
    inferences_count: int
    events_count: int
    reconnect_count: int
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _CameraWorker:
    """Per-camera background loop reading frames via ThreadedStreamReader and sharing GPU runner."""

    def __init__(
        self,
        spec: CameraSpec,
        runner: BaseInferenceRunner,
        infer_lock: threading.Lock,
        publisher: EventPublisher,
        config: AppConfig,
    ) -> None:
        self.spec = spec
        self.runner = runner
        self.infer_lock = infer_lock
        self.publisher = publisher
        self.config = config

        self.safe_source = redact_stream_url(spec.source)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()

        eff_threshold = (
            spec.confidence_threshold
            if spec.confidence_threshold is not None
            else (
                runner.recommended_threshold
                if runner.recommended_threshold is not None
                else config.realtime.confidence_threshold
            )
        )
        alert_classes = spec.alert_classes or list(config.realtime.alert_classes)

        self.smoother = PredictionSmoother(
            classes=runner.class_mapping.classes,
            window_size=spec.smoothing_window,
            method=config.realtime.smoothing_method,
            confidence_threshold=eff_threshold,
            uncertain_label=config.realtime.uncertain_label,
        )
        self.event_detector = EventDetector(
            alert_classes=alert_classes,
            min_consecutive_detections=spec.min_consecutive_detections,
            cooldown_sec=spec.event_cooldown_sec,
        )
        self.roi_cropper: InteractionROICropper | None = None
        if spec.roi_tracking_enabled:
            det_cfg = DetectionTrackingConfig(
                enabled=True,
                detector_backend=spec.detector_backend,
                yolo_model=config.detection.yolo_model,
                person_conf_threshold=config.detection.person_conf_threshold,
                device=config.detection.device if "cuda" in runner.device_label else "cpu",
            )
            self.roi_cropper = InteractionROICropper(config=det_cfg)

        self.reader = ThreadedStreamReader(
            source=spec.source,
            max_buffer_frames=config.realtime.max_buffer_frames,
            reconnect_delay_sec=config.realtime.reconnect_delay_sec,
            max_reconnect_delay_sec=config.realtime.max_reconnect_delay_sec,
            use_ffmpeg_backend=config.realtime.use_ffmpeg_backend,
            nvdec_enabled=spec.nvdec_enabled,
            nvdec_hwaccel=config.acceleration.nvdec_hwaccel,
            pace_file_playback=spec.pace_file_playback,
            loop_file=spec.loop_file,
        )

        self._running = False
        self._last_label = config.realtime.uncertain_label
        self._last_conf = 0.0
        self._last_latency_ms = 0.0
        self._inferences_count = 0
        self._events_count = 0
        self._last_error: str | None = None

    def start(self) -> None:
        self.reader.start()
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._loop,
            name=f"CameraWorker-{self.spec.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        prep = self.runner.preprocessor.preprocessing
        last_infer = 0.0
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if (now - last_infer) >= self.spec.inference_interval_sec:
                    sampled = self.reader.sample_time_window(
                        window_duration_sec=self.spec.clip_duration_sec,
                        num_frames=prep.num_frames,
                        pad_mode=prep.pad_mode,
                    )
                    if sampled is not None:
                        clip_rgb, _, _, _ = sampled
                        probs, latency_ms = self._infer_clip(clip_rgb)
                        last_infer = time.monotonic()

                        pred_lbl, _, conf, _, prob_dict = self.smoother.update(probs)
                        evt = self.event_detector.evaluate(
                            predicted_label=pred_lbl,
                            confidence=conf,
                            probabilities=prob_dict,
                            timestamp_sec=last_infer,
                            source=self.safe_source,
                        )
                        with self._state_lock:
                            self._last_label = pred_lbl
                            self._last_conf = round(conf, 4)
                            self._last_latency_ms = round(latency_ms, 3)
                            self._inferences_count += 1
                            if evt is not None:
                                self._events_count += 1

                        if evt is not None:
                            payload = {
                                **evt.to_dict(),
                                "camera_id": self.spec.camera_id,
                                "backend": self.runner.backend_name,
                                "decoder": self.reader.active_decoder,
                            }
                            self.publisher.publish(payload)

                if self.reader.is_eof and self._inferences_count > 0:
                    break
                time.sleep(0.02)
        except Exception as exc:
            with self._state_lock:
                self._last_error = str(exc)
            logger.error("CameraWorker '%s' encountered error: %s", self.spec.camera_id, exc)
        finally:
            with self._state_lock:
                self._running = False
            self.reader.stop()

    def _infer_clip(self, clip_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        if self.roi_cropper is not None:
            rois, _ = self.roi_cropper.extract_clip_rois(clip_rgb, reset_tracker=True)
            batch = np.stack([self.runner.preprocessor(r.clip_rgb).numpy() for r in rois], axis=0)
            with self.infer_lock:
                t0 = time.perf_counter()
                probs_batch = self.runner.predict_proba(batch)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            classes = self.runner.class_mapping.classes
            alerts = [classes.index(c) for c in (self.spec.alert_classes or ["fighting"]) if c in classes]
            idx = (
                int(np.argmax(np.max(probs_batch[:, alerts], axis=1)))
                if alerts
                else int(np.argmax(np.max(probs_batch, axis=1)))
            )
            return probs_batch[idx], latency_ms

        tensor = self.runner.preprocessor(clip_rgb).unsqueeze(0).numpy()
        with self.infer_lock:
            t0 = time.perf_counter()
            probs = self.runner.predict_proba(tensor)[0]
            latency_ms = (time.perf_counter() - t0) * 1000.0
        return probs, latency_ms

    def status(self) -> CameraRuntimeStatus:
        with self._state_lock:
            return CameraRuntimeStatus(
                camera_id=self.spec.camera_id,
                source=self.safe_source,
                running=self._running,
                decoder=self.reader.active_decoder,
                backend=self.runner.backend_name,
                roi_tracking_enabled=self.roi_cropper is not None,
                camera_fps=round(self.reader.get_measured_fps(), 2),
                last_label=self._last_label,
                last_confidence=self._last_conf,
                last_latency_ms=self._last_latency_ms,
                inferences_count=self._inferences_count,
                events_count=self._events_count,
                reconnect_count=self.reader.reconnect_count,
                last_error=self._last_error,
            )

    def stop(self) -> None:
        self._stop_event.set()
        self.reader.stop()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        with self._state_lock:
            self._running = False


class MultiCameraOrchestrator:
    """Manage concurrent camera/RTSP streams sharing a bounded GPU inference runner."""

    def __init__(
        self,
        runner: BaseInferenceRunner,
        config: AppConfig,
        publisher: EventPublisher | None = None,
    ) -> None:
        self.runner = runner
        self.config = config
        self.publisher = publisher or InMemoryEventBus()
        self.max_cameras = int(config.service.max_cameras)
        self._infer_lock = threading.Lock()
        self._lock = threading.Lock()
        self._workers: dict[str, _CameraWorker] = {}

    def add_camera(self, spec: CameraSpec) -> CameraRuntimeStatus:
        with self._lock:
            if spec.camera_id in self._workers:
                raise ServiceError(f"Camera '{spec.camera_id}' is already registered.")
            if len(self._workers) >= self.max_cameras:
                raise ServiceError(
                    f"Maximum camera limit reached ({self.max_cameras}). "
                    "Increase service.max_cameras after benchmarking RTX 3070 decode/inference load."
                )
            worker = _CameraWorker(
                spec=spec,
                runner=self.runner,
                infer_lock=self._infer_lock,
                publisher=self.publisher,
                config=self.config,
            )
            worker.start()
            self._workers[spec.camera_id] = worker
            return worker.status()

    def remove_camera(self, camera_id: str) -> bool:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker is None:
            return False
        worker.stop()
        return True

    def get_camera(self, camera_id: str) -> CameraRuntimeStatus | None:
        with self._lock:
            worker = self._workers.get(camera_id)
        return worker.status() if worker is not None else None

    def list_cameras(self) -> list[CameraRuntimeStatus]:
        with self._lock:
            workers = list(self._workers.values())
        return [w.status() for w in workers]

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()
