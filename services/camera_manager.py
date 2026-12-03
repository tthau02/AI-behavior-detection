"""Multi-camera RTSP/NVDEC orchestrator sharing a single GPU inference runner cleanly."""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import cv2
import numpy as np

from core.config import AppConfig, DetectionTrackingConfig
from core.constants import SHOPLIFTING_LABEL, WARNING_ZONE_LABEL, WARNING_ZONE_MODE
from core.exceptions import ServiceError
from core.logging import get_logger
from inference.accelerators import BaseInferenceRunner
from inference.postprocess import AlertEvent, EventDetector, PredictionSmoother, suppress_label_probability
from inference.stream_reader import ThreadedStreamReader
from services.event_bus import EventPublisher, InMemoryEventBus
from tracking.bytetrack import ByteTracker, TrackedPerson, are_boxes_interacting
from tracking.detector import (
    BasePersonDetector,
    BasePersonVerifier,
    Detection,
    build_person_detector,
    build_person_verifier,
    is_plausible_pose_person,
)
from tracking.pose_behavior import PoseBehaviorAnalyzer, ShopliftingZone
from tracking.roi import InteractionROI, InteractionROICropper
from tracking.warning_zone import WarningZone, warning_zone_contour
from utils.privacy import redact_stream_url

logger = get_logger(__name__)
_BehaviorPrediction = tuple[np.ndarray, float, list[dict[str, Any]], list[dict[str, Any]]]


@dataclass
class CameraSpec:
    """Configuration for a single camera stream managed by MultiCameraOrchestrator."""

    camera_id: str
    source: str | int
    analysis_mode: str = "behavior"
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
    shoplifting_zone: ShopliftingZone | None = None
    require_shoplifting_zone: bool = False
    source_access_token: str | None = field(default=None, repr=False)
    warning_zone: WarningZone | None = None
    preserve_full_frame: bool = False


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
    analysis_mode: str = "behavior"
    persons_count: int = 0
    last_tracks: list[dict[str, Any]] = field(default_factory=list)
    last_error: str | None = None
    last_probs: dict[str, float] = field(default_factory=dict)
    last_rois: list[dict[str, Any]] = field(default_factory=list)
    last_inference_at: str | None = None
    last_alert_at: str | None = None
    alert_classes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _ShopliftingCandidate:
    track_id: int
    reached_at: float
    roi_id: int
    confidence: float
    probabilities: dict[str, float]
    consecutive_count: int


@dataclass
class _ZonePresence:
    entered_at: float
    last_inside_at: float
    observations: int = 0
    alert_sent: bool = False
    bbox_norm: tuple[float, float, float, float] | None = None
    foot: tuple[float, float] | None = None


class _CameraWorker:
    """Per-camera background loop reading frames via ThreadedStreamReader and sharing GPU runner."""

    def __init__(
        self,
        spec: CameraSpec,
        runner: BaseInferenceRunner,
        infer_lock: threading.Lock,
        publisher: EventPublisher,
        config: AppConfig,
        person_verifier: BasePersonVerifier | None = None,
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
        self._zone_presence: dict[int, _ZonePresence] = {}
        # Track IDs seen clearly outside the zone since they were last inside (new entrants).
        self._zone_outside_seen: dict[int, float] = {}
        # Cache recently rejected non-human zone tracks so the secondary verifier is not re-run every frame.
        self._zone_rejected_at: dict[int, tuple[float, tuple[float, float, float, float]]] = {}
        self._warning_zone_contour = warning_zone_contour(spec.warning_zone) if spec.warning_zone is not None else None
        self._warning_zone_confidence: float | None = None
        self._scoped_shoplifting = spec.require_shoplifting_zone or spec.shoplifting_zone is not None
        self._shoplifting_confirmations: dict[tuple[int, float], int] = {}
        self._reported_shoplifting: set[tuple[int, float]] = set()
        self._shoplifting_roi_scores: dict[int, tuple[int, np.ndarray]] = {}
        self._last_shoplifting_clip_end = -1.0

        eff_threshold = (
            spec.confidence_threshold
            if spec.confidence_threshold is not None
            else (
                runner.recommended_threshold
                if runner.recommended_threshold is not None
                else config.realtime.confidence_threshold
            )
        )
        self.analysis_mode = (
            spec.analysis_mode if spec.analysis_mode in ("person_tracking", "behavior", WARNING_ZONE_MODE) else "behavior"
        )
        self._tracking_only = self.analysis_mode != "behavior"
        self._combines_zone_and_behavior = not self._tracking_only and spec.warning_zone is not None
        self._preserve_full_frame = bool(spec.preserve_full_frame)
        self._warn_in_zone = self.analysis_mode == WARNING_ZONE_MODE or self._combines_zone_and_behavior
        self._combines_tracking_and_behavior = (
            not self._tracking_only
            and (self._preserve_full_frame or self._combines_zone_and_behavior)
            and (spec.roi_tracking_enabled or self._combines_zone_and_behavior)
        )
        alert_classes = spec.alert_classes or list(config.realtime.alert_classes)
        if self._warn_in_zone:
            if spec.warning_zone is None or spec.detector_backend != "yolo":
                raise ServiceError("Warning zone mode requires a configured zone and YOLO person detection.")
        if self.analysis_mode == WARNING_ZONE_MODE:
            alert_classes = [WARNING_ZONE_LABEL]

        self.smoother = PredictionSmoother(
            classes=runner.class_mapping.classes,
            window_size=spec.smoothing_window,
            method=config.realtime.smoothing_method,
            confidence_threshold=eff_threshold,
            uncertain_label=config.realtime.uncertain_label,
        )
        self.event_detector = EventDetector(
            alert_classes=[c for c in alert_classes if not self._scoped_shoplifting or c != SHOPLIFTING_LABEL],
            min_consecutive_detections=spec.min_consecutive_detections,
            cooldown_sec=spec.event_cooldown_sec,
        )
        self._shoplifting_detector = EventDetector(
            alert_classes=[SHOPLIFTING_LABEL],
            min_consecutive_detections=1,
            cooldown_sec=spec.event_cooldown_sec,
        )
        self.roi_cropper: InteractionROICropper | None = None
        self.person_detector: BasePersonDetector | None = None
        self.person_verifier: BasePersonVerifier | None = person_verifier
        self.person_tracker: ByteTracker | None = None
        self.pose_analyzer: PoseBehaviorAnalyzer | None = None
        det_cfg = DetectionTrackingConfig(
            enabled=True,
            detector_backend=spec.detector_backend,
            yolo_model=config.detection.yolo_model,
            person_conf_threshold=config.detection.person_conf_threshold,
            person_iou_threshold=config.detection.person_iou_threshold,
            pose_filter_enabled=config.detection.pose_filter_enabled,
            pose_min_unverified_conf=config.detection.pose_min_unverified_conf,
            device=config.detection.device if "cuda" in runner.device_label else "cpu",
            tracker_high_thresh=config.detection.tracker_high_thresh,
            tracker_low_thresh=config.detection.tracker_low_thresh,
            tracker_match_iou=config.detection.tracker_match_iou,
            tracker_max_age=config.detection.tracker_max_age,
            max_rois_per_window=config.detection.max_rois_per_window,
            interaction_distance_ratio=config.detection.interaction_distance_ratio,
            interaction_expand_ratio=config.detection.interaction_expand_ratio,
            min_roi_size=config.detection.min_roi_size,
            min_cluster_persons=config.detection.min_cluster_persons,
        )
        use_roi_tracking = not self._preserve_full_frame and (
            spec.roi_tracking_enabled or spec.shoplifting_zone is not None
        )
        if self._tracking_only or use_roi_tracking or self._combines_tracking_and_behavior:
            self.person_detector = build_person_detector(det_cfg)
            use_detector_threshold = self._warn_in_zone or (
                self._combines_tracking_and_behavior and spec.detector_backend == "yolo"
            )
            self.person_tracker = ByteTracker(
                high_thresh=det_cfg.person_conf_threshold if use_detector_threshold else det_cfg.tracker_high_thresh,
                low_thresh=det_cfg.tracker_low_thresh,
                match_iou=det_cfg.tracker_match_iou,
                max_age=det_cfg.tracker_max_age,
            )
        if self._warn_in_zone and self.person_verifier is None and config.realtime.warning_zone_verifier_model:
            self.person_verifier = build_person_verifier(
                config.realtime.warning_zone_verifier_model,
                device=det_cfg.device,
                min_person_conf=config.realtime.warning_zone_verifier_min_conf,
            )
        if self.analysis_mode == "behavior" and use_roi_tracking:
            self.roi_cropper = InteractionROICropper(config=det_cfg, detector=self.person_detector)
            self.pose_analyzer = PoseBehaviorAnalyzer(
                shoplifting_reach_timeout_sec=config.realtime.shoplifting_reach_timeout_sec,
                shoplifting_evidence_timeout_sec=config.realtime.shoplifting_evidence_timeout_sec,
                shoplifting_reach_lookback_sec=config.realtime.shoplifting_reach_lookback_sec,
                shoplifting_min_arm_extension_ratio=config.realtime.shoplifting_min_arm_extension_ratio,
                shoplifting_min_tuck_sec=config.realtime.shoplifting_min_tuck_sec,
            )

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
            source_access_token=spec.source_access_token,
        )

        self._running = False
        self._last_label = "tracking" if self._tracking_only else config.realtime.uncertain_label
        self._last_conf = 0.0
        self._last_latency_ms = 0.0
        self._inferences_count = 0
        self._events_count = 0
        self._last_error: str | None = None
        self._last_probs: dict[str, float] = {}
        self._last_rois: list[dict[str, Any]] = []
        self._last_tracks: list[dict[str, Any]] = []
        self._persons_count = 0
        self._last_inference_at: str | None = None
        self._last_alert_at: str | None = None
        self._alert_classes = list(alert_classes)
        self._track_lock = threading.Lock()
        self._recent_tracks: deque[list[TrackedPerson]] = deque(maxlen=8)
        self._recent_fight_clinch_boxes: deque[tuple[float, tuple[float, float, float, float]]] = deque(maxlen=16)
        self._last_track_ts: float = 0.0
        self._pose_peak_scores: dict[str, float] = {
            "fighting": 0.0,
            "falling": 0.0,
            "shoplifting": 0.0,
        }
        self._peak_pose_score_max: float = 0.0
        self._peak_pose_label: str | None = None
        self._peak_pose_ts: float = 0.0
        self._peak_pose_frame_rgb: np.ndarray | None = None
        self._peak_pose_tracks: list[dict[str, Any]] = []
        self._falling_history: deque[float] = deque(maxlen=max(1, int(spec.smoothing_window)))
        self._last_clip_allows_fighting: bool = True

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
        track_interval_sec = min(0.20, max(0.08, float(self.spec.inference_interval_sec)))
        track_zone = (
            self.roi_cropper is not None
            and self.spec.shoplifting_zone is not None
            and SHOPLIFTING_LABEL in self._alert_classes
        )
        clip_follows_tracking = track_zone or self._combines_tracking_and_behavior
        realtime = self.config.realtime
        if self._combines_zone_and_behavior:
            track_interval_sec = realtime.warning_zone_interval_sec
        elif track_zone:
            track_interval_sec = realtime.shoplifting_pose_sample_interval_sec
        last_track = 0.0
        last_track_frame_index = -1
        last_clip_frame_index = -1
        last_reconnect_count = self.reader.reconnect_count
        last_infer = 0.0
        executor = ThreadPoolExecutor(max_workers=1) if self._combines_tracking_and_behavior else None
        pending: tuple[Future[_BehaviorPrediction], np.ndarray, float] | None = None
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if self._tracking_only:
                    if (now - last_infer) >= self.spec.inference_interval_sec:
                        reconnected = self._warn_in_zone and self.reader.reconnect_count != last_reconnect_count
                        backfill = self._warn_in_zone and not reconnected
                        packets = self.reader.get_recent_tracking_frames(
                            last_track_frame_index,
                            sample_interval_sec=0.0,
                            max_age_sec=realtime.warning_zone_backfill_sec,
                            max_samples=realtime.warning_zone_samples_per_cycle if backfill else 1,
                        )
                        if packets and reconnected:
                            last_reconnect_count = self.reader.reconnect_count
                            self._zone_presence.clear()
                            self._zone_outside_seen.clear()
                            self._zone_rejected_at.clear()
                            assert self.person_tracker is not None
                            self.person_tracker.reset()
                        for pkt in packets:
                            if self._stop_event.is_set():
                                break
                            frame_rgb = cv2.cvtColor(pkt.frame_bgr, cv2.COLOR_BGR2RGB)
                            tracks_meta, latency_ms = self._track_frame(frame_rgb, timestamp_sec=pkt.timestamp)
                            last_track_frame_index = pkt.frame_index
                            now_iso = datetime.now(timezone.utc).isoformat()
                            zone_conf = (
                                self._update_warning_zone(frame_rgb, tracks_meta, pkt.timestamp, now_iso)
                                if self._warn_in_zone else None
                            )
                            max_conf = max((float(t["confidence"]) for t in tracks_meta), default=0.0)
                            with self._state_lock:
                                self._last_label = WARNING_ZONE_LABEL if zone_conf is not None else "tracking"
                                self._last_conf = zone_conf if zone_conf is not None else round(max_conf, 4)
                                self._last_latency_ms = round(latency_ms, 3)
                                self._last_tracks = list(tracks_meta)
                                self._persons_count = len(tracks_meta)
                                self._last_rois = []
                                self._last_probs = {}
                                self._last_inference_at = now_iso
                                self._inferences_count += 1
                        if packets:
                            # Keep the warning cadence start-to-start so slow inference adds no second delay.
                            last_infer = now if self._warn_in_zone else time.monotonic()
                            if self._warn_in_zone:
                                continue
                else:
                    if (
                        self.person_detector is not None
                        and self.person_tracker is not None
                        and (now - last_track) >= track_interval_sec
                    ):
                        reconnected = self.reader.reconnect_count != last_reconnect_count
                        if reconnected:
                            last_reconnect_count = self.reader.reconnect_count
                            with self._track_lock:
                                self._recent_tracks.clear()
                                self._recent_fight_clinch_boxes.clear()
                                if self._combines_tracking_and_behavior:
                                    self._zone_presence.clear()
                                    self._zone_outside_seen.clear()
                                    self._zone_rejected_at.clear()
                                    self.person_tracker.reset()
                            if self._combines_tracking_and_behavior:
                                with self._state_lock:
                                    self._warning_zone_confidence = None
                                    self._last_tracks = []
                                    self._persons_count = 0
                            if self.pose_analyzer is not None:
                                self.pose_analyzer.reset()
                            self._shoplifting_confirmations.clear()
                            self._reported_shoplifting.clear()
                        if self._warn_in_zone:
                            packets = self.reader.get_recent_tracking_frames(
                                last_track_frame_index,
                                sample_interval_sec=0.0,
                                max_age_sec=realtime.warning_zone_backfill_sec,
                                max_samples=realtime.warning_zone_samples_per_cycle if not reconnected else 1,
                            )
                        elif (track_zone or self.pose_analyzer is not None) and not reconnected:
                            packets = self.reader.get_recent_tracking_frames(
                                last_track_frame_index,
                                sample_interval_sec=realtime.shoplifting_pose_sample_interval_sec,
                                max_age_sec=realtime.shoplifting_pose_backfill_sec if track_zone else 1.2,
                                max_samples=realtime.shoplifting_pose_samples_per_cycle if track_zone else 3,
                            )
                        else:
                            latest = self.reader.get_latest_frame()
                            packets = [latest] if latest is not None and latest.frame_index != last_track_frame_index else []
                        for pkt in packets:
                            if self._stop_event.is_set():
                                return
                            frame_rgb = cv2.cvtColor(pkt.frame_bgr, cv2.COLOR_BGR2RGB)
                            tracks_meta, _ = self._track_frame(frame_rgb, timestamp_sec=pkt.timestamp)
                            last_track_frame_index = pkt.frame_index
                            if self._warn_in_zone:
                                confidence = self._update_warning_zone(
                                    frame_rgb, tracks_meta, pkt.timestamp, datetime.now(timezone.utc).isoformat()
                                )
                                with self._state_lock:
                                    self._warning_zone_confidence = confidence
                        if packets:
                            last_track = now if self._warn_in_zone else time.monotonic()
                            with self._state_lock:
                                self._last_tracks = list(tracks_meta)
                                self._persons_count = len(tracks_meta)

                    urgent_pose = (
                        self._has_urgent_pose_alert()
                        and self._last_label not in self._alert_classes
                        and (now - last_infer) >= track_interval_sec
                    )
                    due = urgent_pose or (now - last_infer) >= self.spec.inference_interval_sec
                    if pending is not None and pending[0].done():
                        future, clip_rgb, clip_end = pending
                        self._complete_behavior_inference(clip_rgb, clip_end, future.result())
                        pending = None
                    elif pending is None and due and (
                        not clip_follows_tracking or last_track_frame_index > last_clip_frame_index
                    ):
                        sampled = self.reader.sample_time_window(
                            window_duration_sec=self.spec.clip_duration_sec,
                            num_frames=prep.num_frames,
                            pad_mode=prep.pad_mode,
                            end_frame_index=last_track_frame_index if clip_follows_tracking else None,
                        )
                        if sampled is not None:
                            clip_rgb, _, _, clip_end = sampled
                            last_clip_frame_index = last_track_frame_index
                            if executor is None:
                                result = self._infer_clip(clip_rgb, clip_end)
                                last_infer = time.monotonic()
                                self._complete_behavior_inference(clip_rgb, clip_end, result)
                            else:
                                pending = (executor.submit(self._infer_clip, clip_rgb, clip_end), clip_rgb, clip_end)
                                last_infer = time.monotonic()

                if self.reader.is_eof and self._inferences_count > 0 and pending is None:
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
            if executor is not None:
                executor.shutdown(cancel_futures=True)

    def _complete_behavior_inference(
        self,
        clip_rgb: np.ndarray,
        clip_end: float,
        result: _BehaviorPrediction,
    ) -> None:
        probs, latency_ms, rois_meta, fallback_tracks_meta = result
        evaluated_at = time.monotonic()
        now_iso = datetime.now(timezone.utc).isoformat()
        pose_scores, peak_frame_rgb, peak_tracks, peak_label, peak_ts = self._consume_pose_bundle()
        pred_lbl, conf, prob_dict = self._fuse_predictions(probs, pose_scores)
        if (
            pred_lbl in self._alert_classes
            and rois_meta
            and not any(r.get("label") == pred_lbl for r in rois_meta)
        ):
            target_roi = (
                next(
                    (
                        r
                        for r in rois_meta
                        if int(r.get("num_persons", 0)) >= 2
                        and not r.get("is_full_frame_fallback")
                    ),
                    None,
                )
                if pred_lbl == "fighting"
                else rois_meta[0]
            )
            if target_roi is not None:
                target_roi["label"] = pred_lbl
                target_roi["confidence"] = round(conf, 4)

        classes = self.runner.class_mapping.classes
        raw_fight_prob = float(probs[classes.index("fighting")]) if "fighting" in classes else 0.0
        pose_fight_score = float(pose_scores.get("fighting", 0.0))
        fast_confirm_fighting = (
            pred_lbl == "fighting"
            and self._last_clip_allows_fighting
            and (
                (raw_fight_prob >= 0.65 and pose_fight_score >= 0.55)
                or raw_fight_prob >= 0.92
            )
        )
        evt = self.event_detector.evaluate(
            predicted_label=pred_lbl,
            confidence=conf,
            probabilities=prob_dict,
            timestamp_sec=evaluated_at,
            source=self.safe_source,
            fast_confirm=fast_confirm_fighting,
        )
        suspect = self._confirm_shoplifting(clip_end, evaluated_at)
        reported_track_id = None
        if evt is None and suspect is not None:
            evt = self._shoplifting_detector.evaluate(
                predicted_label=SHOPLIFTING_LABEL,
                confidence=suspect.confidence,
                probabilities=suspect.probabilities,
                timestamp_sec=evaluated_at,
                source=self.safe_source,
            )
            if evt is not None:
                self._reported_shoplifting.add((suspect.track_id, suspect.reached_at))
                reported_track_id = suspect.track_id
                evt.consecutive_count = suspect.consecutive_count
                pred_lbl = SHOPLIFTING_LABEL
                conf = suspect.confidence
                prob_dict = suspect.probabilities
                for roi in rois_meta:
                    if roi["roi_id"] == suspect.roi_id:
                        roi["label"] = pred_lbl
                        roi["confidence"] = round(conf, 4)
                        break
        with self._state_lock:
            self._last_label = pred_lbl
            self._last_conf = round(conf, 4)
            self._last_latency_ms = round(latency_ms, 3)
            self._last_probs = dict(prob_dict)
            self._last_rois = list(rois_meta)
            if fallback_tracks_meta:
                self._last_tracks = list(fallback_tracks_meta)
                self._persons_count = len(fallback_tracks_meta)
            snapshot_tracks = list(self._last_tracks)
            self._last_inference_at = now_iso
            self._inferences_count += 1
            if evt is not None:
                self._events_count += 1
                self._last_alert_at = evt.timestamp_iso

        if evt is not None:
            use_pose_peak = (
                peak_frame_rgb is not None
                and peak_label == evt.label
                and (evaluated_at - peak_ts) <= max(2.0, self.spec.clip_duration_sec)
            )
            if use_pose_peak:
                snap_frame = peak_frame_rgb
                snap_tracks = peak_tracks
            else:
                snap_frame = self._select_clip_action_frame(clip_rgb, rois_meta, evt.label)
                snap_tracks = self._detect_snapshot_tracks(snap_frame, snapshot_tracks)
            snapshot_saved = self._save_event_snapshot(
                evt.event_id,
                snap_frame,
                rois_meta,
                snap_tracks,
                alert_label=evt.label,
                alert_conf=evt.confidence,
            )
            payload = {
                **evt.to_dict(),
                "camera_id": self.spec.camera_id,
                "backend": self.runner.backend_name,
                "decoder": self.reader.active_decoder,
                "rois": rois_meta,
                "tracks": snap_tracks,
                "snapshot_available": snapshot_saved,
            }
            if reported_track_id is not None:
                payload["track_id"] = reported_track_id
            self.publisher.publish(payload)

    @staticmethod
    def _bbox_iou_norm(
        box_a: tuple[float, float, float, float] | None,
        box_b: tuple[float, float, float, float] | None,
    ) -> float:
        if box_a is None or box_b is None:
            return 0.0
        ix1 = max(box_a[0], box_b[0])
        iy1 = max(box_a[1], box_b[1])
        ix2 = min(box_a[2], box_b[2])
        iy2 = min(box_a[3], box_b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(1e-6, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        return inter / max(1e-6, area_a + area_b - inter)

    def _match_occluded_zone_occupant(
        self,
        bbox_norm: tuple[float, float, float, float],
        foot: tuple[float, float],
        timestamp: float,
        all_live_ids: set[int],
        occlusion_grace: float,
    ) -> int | None:
        best_tid: int | None = None
        best_score = -1.0
        for old_tid, old_p in self._zone_presence.items():
            if not old_p.alert_sent or old_tid in all_live_ids:
                continue
            if timestamp - old_p.last_inside_at > occlusion_grace:
                continue
            iou = self._bbox_iou_norm(bbox_norm, old_p.bbox_norm)
            foot_dist = (
                float(np.hypot(foot[0] - old_p.foot[0], foot[1] - old_p.foot[1]))
                if old_p.foot is not None
                else 1.0
            )
            # Strict same-spot match so a different person nearby is never mistaken for an occluded occupant.
            if iou >= 0.45 or foot_dist <= 0.05:
                score = iou + max(0.0, 0.05 - foot_dist)
                if score > best_score:
                    best_score = score
                    best_tid = old_tid
        return best_tid

    def _verify_warning_zone_person(
        self,
        frame_rgb: np.ndarray,
        track: dict[str, Any],
        bbox_t: tuple[float, float, float, float],
        timestamp: float,
    ) -> bool:
        config = self.config.realtime
        conf = float(track["confidence"])
        if conf < float(config.warning_zone_min_conf):
            return False
        kpts = track.get("keypoints")
        if kpts is not None and self.config.detection.pose_filter_enabled:
            if not is_plausible_pose_person(
                bbox_t[1],
                1,
                conf,
                kpts,
                min_unverified_conf=max(0.58, float(self.config.detection.pose_min_unverified_conf)),
            ):
                return False
        if self.person_verifier is None:
            return True
        tid = int(track["track_id"])
        cached = self._zone_rejected_at.get(tid)
        if cached is not None:
            prev_ts, prev_box = cached
            shift = max(abs(bbox_t[i] - prev_box[i]) for i in range(4))
            if (timestamp - prev_ts) < 1.0 and shift < 0.08:
                return False
        confirmed = self.person_verifier.verify_person(
            frame_rgb,
            bbox_t,
            min_person_conf=config.warning_zone_verifier_min_conf,
        )
        if not confirmed:
            self._zone_rejected_at[tid] = (timestamp, bbox_t)
            return False
        self._zone_rejected_at.pop(tid, None)
        return True

    def _update_warning_zone(
        self,
        frame_rgb: np.ndarray,
        tracks: list[dict[str, Any]],
        timestamp: float,
        timestamp_iso: str,
    ) -> float | None:
        assert self._warning_zone_contour is not None
        config = self.config.realtime
        occlusion_grace = max(float(config.warning_zone_rearm_sec), float(config.warning_zone_occlusion_grace_sec))
        all_live_ids: set[int] = set()
        outside_clear_ids: set[int] = set()
        inside_entries: list[tuple[dict[str, Any], tuple[float, float, float, float], tuple[float, float]]] = []

        for track in tracks:
            if track["time_since_update"]:
                continue
            tid = int(track["track_id"])
            all_live_ids.add(tid)
            x1, y1, x2, foot_y = track["bbox_norm"]
            foot_x = (x1 + x2) / 2
            dist = cv2.pointPolygonTest(self._warning_zone_contour, (foot_x, foot_y), measureDist=True)
            if dist >= -1e-7:
                inside_entries.append((track, (float(x1), float(y1), float(x2), float(foot_y)), (float(foot_x), float(foot_y))))
            elif dist < -0.02:
                outside_clear_ids.add(tid)
                self._zone_outside_seen[tid] = timestamp

        inside_ids = {int(t["track_id"]) for t, _, _ in inside_entries}
        active_confidence: float | None = None

        for track, bbox_t, foot_pt in inside_entries:
            track_id = int(track["track_id"])
            presence = self._zone_presence.get(track_id)
            if presence is not None and timestamp - presence.last_inside_at >= occlusion_grace:
                presence = None
            if presence is None:
                # A track seen walking in from outside is always a new person: alert immediately, no hand-over.
                entered_from_outside = track_id in self._zone_outside_seen
                matched_old = None if entered_from_outside else self._match_occluded_zone_occupant(
                    bbox_t, foot_pt, timestamp, all_live_ids, occlusion_grace
                )
                if matched_old is not None:
                    old_p = self._zone_presence.pop(matched_old)
                    presence = self._zone_presence[track_id] = _ZonePresence(
                        entered_at=old_p.entered_at,
                        last_inside_at=timestamp,
                        observations=old_p.observations,
                        alert_sent=True,
                        bbox_norm=bbox_t,
                        foot=foot_pt,
                    )
                else:
                    presence = self._zone_presence[track_id] = _ZonePresence(
                        timestamp, timestamp, bbox_norm=bbox_t, foot=foot_pt
                    )
            self._zone_outside_seen.pop(track_id, None)
            presence.last_inside_at = timestamp
            presence.observations += 1
            presence.bbox_norm = bbox_t
            presence.foot = foot_pt
            confidence = float(track["confidence"])
            if not presence.alert_sent and timestamp - presence.entered_at >= config.warning_zone_presence_sec:
                if self._verify_warning_zone_person(frame_rgb, track, bbox_t, timestamp):
                    self._publish_warning_zone_event(frame_rgb, track, presence.observations, timestamp, timestamp_iso)
                    presence.alert_sent = True
            if presence.alert_sent:
                active_confidence = max(active_confidence or 0.0, confidence)

        # Keep active inside occupants; retain occluded occupants up to occlusion_grace unless clearly seen outside for rearm_sec.
        retained: dict[int, _ZonePresence] = {}
        for tid, presence in self._zone_presence.items():
            if tid in inside_ids:
                retained[tid] = presence
            elif presence.alert_sent:
                clearly_left = tid in outside_clear_ids and (timestamp - presence.last_inside_at >= config.warning_zone_rearm_sec)
                if not clearly_left and (timestamp - presence.last_inside_at < occlusion_grace):
                    retained[tid] = presence
        self._zone_presence = retained
        self._zone_outside_seen = {
            tid: seen_at
            for tid, seen_at in self._zone_outside_seen.items()
            if tid in all_live_ids or timestamp - seen_at < occlusion_grace
        }
        self._zone_rejected_at = {
            tid: entry
            for tid, entry in self._zone_rejected_at.items()
            if tid in all_live_ids or timestamp - entry[0] < occlusion_grace
        }
        return active_confidence

    def _publish_warning_zone_event(
        self,
        frame_rgb: np.ndarray,
        track: dict[str, Any],
        observations: int,
        timestamp: float,
        timestamp_iso: str,
    ) -> None:
        event = AlertEvent(
            event_id=uuid4().hex,
            timestamp_iso=timestamp_iso,
            monotonic_sec=timestamp,
            label=WARNING_ZONE_LABEL,
            confidence=float(track["confidence"]),
            consecutive_count=observations,
            probabilities={},
            source=self.safe_source,
            advisory_note="Review the snapshot to verify the presence of a person in the configured zone.",
        )
        snapshot_saved = self._save_event_snapshot(event.event_id, frame_rgb, [], [track], alert_label=event.label)
        self.publisher.publish({
            **event.to_dict(),
            "camera_id": self.spec.camera_id,
            "backend": self.spec.detector_backend,
            "decoder": self.reader.active_decoder,
            "tracks": [track],
            "track_id": track["track_id"],
            "snapshot_available": snapshot_saved,
        })
        with self._state_lock:
            self._events_count += 1
            self._last_alert_at = timestamp_iso

    def _has_urgent_pose_alert(self) -> bool:
        if self.pose_analyzer is None:
            return False
        threshold = self.smoother.confidence_threshold
        with self._state_lock:
            return any(
                float(self._pose_peak_scores.get(cls_name, 0.0)) >= threshold
                for cls_name in self._alert_classes
            )

    def _consume_pose_bundle(
        self,
    ) -> tuple[dict[str, float], np.ndarray | None, list[dict[str, Any]], str | None, float]:
        with self._state_lock:
            scores = dict(self._pose_peak_scores)
            peak_frame = self._peak_pose_frame_rgb
            peak_tracks = list(self._peak_pose_tracks)
            peak_label = self._peak_pose_label
            peak_ts = self._peak_pose_ts
            self._pose_peak_scores = {
                "fighting": 0.0,
                "falling": 0.0,
                "shoplifting": 0.0,
            }
            self._peak_pose_score_max = 0.0
            self._peak_pose_label = None
            self._peak_pose_ts = 0.0
            self._peak_pose_frame_rgb = None
            self._peak_pose_tracks = []
            return scores, peak_frame, peak_tracks, peak_label, peak_ts

    def _consume_pose_scores(self) -> dict[str, float]:
        return self._consume_pose_bundle()[0]

    @staticmethod
    def _select_clip_action_frame(
        clip_rgb: np.ndarray,
        rois_meta: Sequence[dict[str, Any]],
        alert_label: str,
    ) -> np.ndarray:
        """Select the exact clip frame where motion energy inside the alert ROI peaks."""
        t_len, frame_h, frame_w, _ = clip_rgb.shape
        if t_len <= 1:
            return clip_rgb[-1]

        target_roi = next((r for r in rois_meta if r.get("label") == alert_label), None)
        if target_roi is None and rois_meta:
            target_roi = rois_meta[0]

        x1, y1, x2, y2 = (0, 0, frame_w, frame_h)
        if target_roi is not None and not target_roi.get("is_full_frame_fallback"):
            bx1, by1, bx2, by2 = [int(v) for v in target_roi.get("bbox_xyxy", (0, 0, frame_w, frame_h))]
            if bx2 > bx1 + 8 and by2 > by1 + 8:
                x1, y1, x2, y2 = max(0, bx1), max(0, by1), min(frame_w, bx2), min(frame_h, by2)

        roi_crop = clip_rgb[:, y1:y2, x1:x2]
        step_h = max(1, (y2 - y1) // 64)
        step_w = max(1, (x2 - x1) // 64)
        small = roi_crop[:, ::step_h, ::step_w, :].astype(np.float32)

        best_idx = t_len // 2
        best_score = -1.0
        for t in range(1, t_len):
            diff_prev = float(np.mean(np.abs(small[t] - small[t - 1])))
            diff_next = float(np.mean(np.abs(small[t + 1] - small[t]))) if (t + 1) < t_len else diff_prev
            motion = 0.5 * (diff_prev + diff_next)
            if motion > best_score:
                best_score = motion
                best_idx = t
        return clip_rgb[best_idx]

    def _detect_snapshot_tracks(
        self,
        frame_rgb: np.ndarray,
        fallback_tracks: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if self.person_detector is None:
            return list(fallback_tracks)
        frame_h, frame_w, _ = frame_rgb.shape
        with self.infer_lock:
            dets = self.person_detector.detect(frame_rgb)
        if not dets:
            return list(fallback_tracks)
        serialized: list[dict[str, Any]] = []
        w = max(1, int(frame_w))
        h = max(1, int(frame_h))
        for idx, det in enumerate(dets, start=1):
            serialized.append(
                {
                    "track_id": idx,
                    "bbox_norm": [
                        round(max(0.0, min(1.0, det.x1 / w)), 4),
                        round(max(0.0, min(1.0, det.y1 / h)), 4),
                        round(max(0.0, min(1.0, det.x2 / w)), 4),
                        round(max(0.0, min(1.0, det.y2 / h)), 4),
                    ],
                    "confidence": round(float(det.confidence), 4),
                    "label": "person",
                }
            )
        return serialized

    @staticmethod
    def _boost_class_probability(fused: np.ndarray, cls_idx: int, score: float) -> None:
        if score <= fused[cls_idx]:
            return
        fused[cls_idx] = min(1.0, float(score))
        other_sum = float(np.sum(fused) - fused[cls_idx])
        if other_sum > 0.0:
            scale = max(0.0, 1.0 - fused[cls_idx]) / other_sum
            for i in range(len(fused)):
                if i != cls_idx:
                    fused[i] *= scale

    @staticmethod
    def _remove_shoplifting_score(probs: np.ndarray, classes: Sequence[str]) -> None:
        probs[classes.index(SHOPLIFTING_LABEL)] = 0.0

    @staticmethod
    def _fold_shoplifting_into_normal(probs: np.ndarray, classes: Sequence[str]) -> None:
        s_idx = classes.index(SHOPLIFTING_LABEL)
        val = float(probs[s_idx])
        probs[s_idx] = 0.0
        if "normal" in classes and val > 0.0:
            probs[classes.index("normal")] += val

    def _fuse_predictions(
        self,
        probs: np.ndarray,
        pose_scores: dict[str, float],
        allow_fighting: bool | None = None,
    ) -> tuple[str, float, dict[str, float]]:
        classes = self.runner.class_mapping.classes
        fused = np.array(probs, dtype=np.float64)
        fighting_allowed = (
            self._last_clip_allows_fighting if allow_fighting is None else bool(allow_fighting)
        )
        if "fighting" in classes:
            f_idx = classes.index("fighting")
            pose_fight = float(pose_scores.get("fighting", 0.0))
            uncorroborated_min = float(self.config.realtime.fighting_uncorroborated_min_model_score)
            if self.roi_cropper is not None and not fighting_allowed:
                fused = suppress_label_probability(fused, classes, "fighting", "normal")
            elif (
                self.pose_analyzer is not None
                and uncorroborated_min > 0.0
                and pose_fight < 0.50
                and fused[f_idx] < uncorroborated_min
            ):
                fused = suppress_label_probability(fused, classes, "fighting", "normal")
            elif fused[f_idx] >= self.config.realtime.fighting_pose_min_model_score:
                self._boost_class_probability(fused, f_idx, pose_fight)

        if SHOPLIFTING_LABEL in classes:
            if SHOPLIFTING_LABEL not in self._alert_classes:
                self._fold_shoplifting_into_normal(fused, classes)
            elif self._scoped_shoplifting:
                self._remove_shoplifting_score(fused, classes)
            else:
                s_idx = classes.index(SHOPLIFTING_LABEL)
                self._boost_class_probability(fused, s_idx, float(pose_scores.get(SHOPLIFTING_LABEL, 0.0)))

        pred_lbl, _, conf, _, prob_dict = self.smoother.update(fused)
        if (self._scoped_shoplifting or SHOPLIFTING_LABEL not in self._alert_classes) and pred_lbl == SHOPLIFTING_LABEL:
            pred_lbl = self.smoother.uncertain_label
        if self.pose_analyzer is not None:
            self._falling_history.append(float(pose_scores.get("falling", 0.0)))
            avg_falling = float(sum(self._falling_history) / max(1, len(self._falling_history)))
            prob_dict["falling"] = round(avg_falling, 6)
            if "falling" in self._alert_classes and avg_falling >= self.smoother.confidence_threshold:
                if pred_lbl not in self._alert_classes or avg_falling > conf:
                    pred_lbl = "falling"
                    conf = avg_falling
        return pred_lbl, conf, prob_dict

    def _confirm_shoplifting(
        self, clip_end: float, evaluated_at: float,
    ) -> _ShopliftingCandidate | None:
        if not self._scoped_shoplifting or self.spec.shoplifting_zone is None or self.pose_analyzer is None:
            return None
        if SHOPLIFTING_LABEL not in self._alert_classes:
            return None
        max_age = self.config.realtime.shoplifting_evidence_timeout_sec
        if evaluated_at - clip_end > max_age or clip_end - self._last_shoplifting_clip_end > max_age:
            self._shoplifting_confirmations.clear()
        if evaluated_at - clip_end > max_age or clip_end <= self._last_shoplifting_clip_end:
            return None
        self._last_shoplifting_clip_end = clip_end
        evidence = self.pose_analyzer.shoplifting_evidence(clip_end)
        self._reported_shoplifting.intersection_update(evidence.items())
        confirmations: dict[tuple[int, float], int] = {}
        confirmed: list[_ShopliftingCandidate] = []
        classes = self.runner.class_mapping.classes
        for track_id, reached_at in evidence.items():
            score = self._shoplifting_roi_scores.get(track_id)
            if score is None:
                continue
            roi_id, probs = score
            best = int(np.argmax(probs))
            confidence = float(probs[best])
            if classes[best] != SHOPLIFTING_LABEL or confidence < self.smoother.confidence_threshold:
                continue
            key = (track_id, reached_at)
            if key in self._reported_shoplifting:
                continue
            confirmations[key] = self._shoplifting_confirmations.get(key, 0) + 1
            if confirmations[key] >= self.config.realtime.shoplifting_confirmation_windows:
                confirmed.append(_ShopliftingCandidate(
                    track_id=track_id,
                    reached_at=reached_at,
                    roi_id=roi_id,
                    confidence=confidence,
                    probabilities=dict(zip(classes, map(float, probs))),
                    consecutive_count=confirmations[key],
                ))
        self._shoplifting_confirmations = confirmations
        return max(confirmed, key=lambda item: item.confidence, default=None)

    def _add_shoplifting_roi(
        self,
        clip_rgb: np.ndarray,
        clip_end: float,
        track_envelopes: dict[int, list[float]],
        rois: list[InteractionROI],
    ) -> None:
        if self.roi_cropper is None or self.pose_analyzer is None or self.spec.shoplifting_zone is None:
            return
        if SHOPLIFTING_LABEL not in self._alert_classes or SHOPLIFTING_LABEL not in self.runner.class_mapping.classes:
            return
        evidence = self.pose_analyzer.shoplifting_evidence(clip_end)
        candidates = [
            tid for tid, reached_at in evidence.items()
            if tid in track_envelopes and (tid, reached_at) not in self._reported_shoplifting
        ]
        if not candidates:
            return
        track_id = max(
            candidates,
            key=lambda tid: (self._shoplifting_confirmations.get((tid, evidence[tid]), 0), evidence[tid]),
        )
        if any(not roi.is_full_frame_fallback and roi.track_ids == [track_id] for roi in rois):
            return
        roi = self.roi_cropper.build_rois_from_envelopes(clip_rgb, {track_id: track_envelopes[track_id]})[0]
        if not roi.is_full_frame_fallback:
            roi.roi_id = len(rois)
            rois.append(roi)

    @staticmethod
    def _collect_track_envelopes(
        track_frames: Sequence[Sequence[TrackedPerson]],
    ) -> dict[int, list[float]]:
        envelopes: dict[int, list[float]] = {}
        for tracks in track_frames:
            for trk in tracks:
                if trk.track_id not in envelopes:
                    envelopes[trk.track_id] = [trk.x1, trk.y1, trk.x2, trk.y2]
                else:
                    env = envelopes[trk.track_id]
                    env[0] = min(env[0], trk.x1)
                    env[1] = min(env[1], trk.y1)
                    env[2] = max(env[2], trk.x2)
                    env[3] = max(env[3], trk.y2)
        return envelopes

    @staticmethod
    def _compute_snapshot_zoom_crop(
        frame_w: int,
        frame_h: int,
        zoom_factor: float,
        tracks_meta: Sequence[dict[str, Any]] = (),
        zone: tuple[float, float, float, float] | None = None,
    ) -> tuple[int, int, int, int]:
        """Compute an aspect-preserving crop box focused on the intruder and zone."""
        if zoom_factor <= 1.0 or frame_w < 4 or frame_h < 4:
            return 0, 0, frame_w, frame_h

        crop_w = max(2, min(frame_w, int(round(frame_w / zoom_factor))))
        crop_h = max(2, min(frame_h, int(round(frame_h / zoom_factor))))

        px_boxes: list[tuple[float, float, float, float]] = []
        for trk in tracks_meta:
            bbox = trk.get("bbox_norm")
            if bbox and len(bbox) == 4:
                px_boxes.append((
                    float(bbox[0]) * frame_w,
                    float(bbox[1]) * frame_h,
                    float(bbox[2]) * frame_w,
                    float(bbox[3]) * frame_h,
                ))

        person_box: tuple[float, float, float, float] | None = None
        if px_boxes:
            person_box = (
                min(b[0] for b in px_boxes),
                min(b[1] for b in px_boxes),
                max(b[2] for b in px_boxes),
                max(b[3] for b in px_boxes),
            )
            pcx = (person_box[0] + person_box[2]) * 0.5
            pcy = (person_box[1] + person_box[3]) * 0.5
        else:
            pcx = frame_w * 0.5
            pcy = frame_h * 0.5

        if zone is not None:
            zcx = (zone[0] + zone[2]) * 0.5 * frame_w
            zcy = (zone[1] + zone[3]) * 0.5 * frame_h
            anchor_x = (0.65 * pcx + 0.35 * zcx) if person_box is not None else zcx
            anchor_y = (0.65 * pcy + 0.35 * zcy) if person_box is not None else zcy
        else:
            anchor_x, anchor_y = pcx, pcy

        crop_x1 = max(0, min(frame_w - crop_w, int(round(anchor_x - crop_w * 0.5))))
        crop_y1 = max(0, min(frame_h - crop_h, int(round(anchor_y - crop_h * 0.5))))

        # Keep the detected person and label padding inside the zoomed viewport when possible.
        if person_box is not None:
            pad_x = 24.0
            pad_top, pad_bottom = 32.0, 20.0
            if (person_box[2] - person_box[0]) + 2 * pad_x <= crop_w:
                if person_box[0] - pad_x < crop_x1:
                    crop_x1 = int(round(person_box[0] - pad_x))
                elif person_box[2] + pad_x > crop_x1 + crop_w:
                    crop_x1 = int(round(person_box[2] + pad_x - crop_w))
            if (person_box[3] - person_box[1]) + pad_top + pad_bottom <= crop_h:
                if person_box[1] - pad_top < crop_y1:
                    crop_y1 = int(round(person_box[1] - pad_top))
                elif person_box[3] + pad_bottom > crop_y1 + crop_h:
                    crop_y1 = int(round(person_box[3] + pad_bottom - crop_h))
            crop_x1 = max(0, min(frame_w - crop_w, crop_x1))
            crop_y1 = max(0, min(frame_h - crop_h, crop_y1))

        return crop_x1, crop_y1, crop_x1 + crop_w, crop_y1 + crop_h

    def _save_event_snapshot(
        self,
        event_id: str,
        frame_rgb: np.ndarray,
        rois_meta: list[dict[str, Any]],
        tracks_meta: Sequence[dict[str, Any]] = (),
        alert_label: str | None = None,
        alert_conf: float | None = None,
    ) -> bool:
        if not self.config.service.save_event_snapshots:
            return False
        if not re.fullmatch(r"[A-Za-z0-9_-]+", event_id):
            return False
        try:
            snap_dir = Path(self.config.service.snapshot_dir)
            snap_dir.mkdir(parents=True, exist_ok=True)
            bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            frame_h, frame_w = bgr.shape[:2]

            zone = None
            outline = self._warning_zone_contour if alert_label == WARNING_ZONE_LABEL else None
            if alert_label == SHOPLIFTING_LABEL:
                zone = self.spec.shoplifting_zone
            elif outline is not None:
                x_min, y_min = outline.min(axis=0)
                x_max, y_max = outline.max(axis=0)
                zone = (float(x_min), float(y_min), float(x_max), float(y_max))

            zoom_factor = (
                float(self.config.realtime.warning_zone_snapshot_zoom)
                if alert_label == WARNING_ZONE_LABEL
                else 1.0
            )
            crop_x1, crop_y1, crop_x2, crop_y2 = self._compute_snapshot_zoom_crop(
                frame_w,
                frame_h,
                zoom_factor,
                tracks_meta=tracks_meta,
                zone=zone,
            )
            crop_w = max(1, crop_x2 - crop_x1)
            crop_h = max(1, crop_y2 - crop_y1)
            if crop_w < frame_w or crop_h < frame_h:
                bgr = cv2.resize(
                    bgr[crop_y1:crop_y2, crop_x1:crop_x2],
                    (frame_w, frame_h),
                    interpolation=cv2.INTER_LINEAR,
                )

            scale_x = frame_w / crop_w
            scale_y = frame_h / crop_h
            map_x = lambda x_px: int(round((x_px - crop_x1) * scale_x))
            map_y = lambda y_px: int(round((y_px - crop_y1) * scale_y))

            for trk in tracks_meta:
                bbox = trk.get("bbox_norm")
                if not bbox or len(bbox) != 4:
                    continue
                tx1 = map_x(float(bbox[0]) * frame_w)
                ty1 = map_y(float(bbox[1]) * frame_h)
                tx2 = map_x(float(bbox[2]) * frame_w)
                ty2 = map_y(float(bbox[3]) * frame_h)
                if tx2 > tx1 and ty2 > ty1:
                    cv2.rectangle(bgr, (tx1, ty1), (tx2, ty2), (255, 190, 40), 2)
                    cv2.putText(
                        bgr,
                        f"#{trk.get('track_id', 0)}",
                        (max(4, tx1), max(18, ty1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (255, 220, 120),
                        2,
                        cv2.LINE_AA,
                    )
            for roi in rois_meta:
                if roi.get("is_full_frame_fallback"):
                    continue
                rx1, ry1, rx2, ry2 = [int(v) for v in roi.get("bbox_xyxy", (0, 0, 0, 0))]
                x1, y1, x2, y2 = map_x(rx1), map_y(ry1), map_x(rx2), map_y(ry2)
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 68, 255), 3)
            if outline is not None:
                vertices = np.array([
                    (map_x(x * (frame_w - 1)), map_y(y * (frame_h - 1))) for x, y in outline
                ], dtype=np.int32)
                cv2.polylines(bgr, [vertices], True, (60, 60, 255), 1, cv2.LINE_AA)
            elif zone is not None:
                left, top, right, bottom = zone
                p1 = (map_x(left * (frame_w - 1)), map_y(top * (frame_h - 1)))
                p2 = (map_x(right * (frame_w - 1)), map_y(bottom * (frame_h - 1)))
                zone_color = (36, 191, 251)
                cv2.rectangle(bgr, p1, p2, zone_color, 3)
                label_x = max(8, min(max(8, frame_w - 160), p1[0]))
                label_y = max(22, min(max(22, frame_h - 8), p1[1] - 8))
                cv2.putText(bgr, "Vung dat do", (label_x, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, zone_color, 2, cv2.LINE_AA)
            out_path = snap_dir / f"{event_id}.jpg"
            return bool(cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85]))
        except Exception as exc:
            logger.warning("Failed to save snapshot for event '%s': %s", event_id, exc)
            return False

    @staticmethod
    def _serialize_tracks(
        tracks: list[TrackedPerson],
        frame_w: int,
        frame_h: int,
        matched_kpts: dict[int, tuple[tuple[float, float, float], ...] | None] | None = None,
        observed: dict[int, Detection] | None = None,
    ) -> list[dict[str, Any]]:
        w = max(1, int(frame_w))
        h = max(1, int(frame_h))
        serialized: list[dict[str, Any]] = []
        for trk in tracks:
            detection = observed.get(trk.track_id) if observed is not None else None
            box = detection if detection is not None else trk
            entry: dict[str, Any] = {
                "track_id": int(trk.track_id),
                "bbox_norm": [
                    round(max(0.0, min(1.0, box.x1 / w)), 4),
                    round(max(0.0, min(1.0, box.y1 / h)), 4),
                    round(max(0.0, min(1.0, box.x2 / w)), 4),
                    round(max(0.0, min(1.0, box.y2 / h)), 4),
                ],
                "confidence": round(float(trk.confidence), 4),
                "hits": int(trk.hits),
                "time_since_update": int(trk.time_since_update),
                "label": "person",
            }
            kpts = detection.keypoints if detection is not None else (matched_kpts or {}).get(trk.track_id)
            if kpts is not None:
                entry["keypoints"] = [
                    [
                        round(max(0.0, min(1.0, kx / w)), 4),
                        round(max(0.0, min(1.0, ky / h)), 4),
                        round(float(kc), 3),
                    ]
                    for kx, ky, kc in kpts
                ]
            serialized.append(entry)
        return serialized

    def _track_frame(
        self,
        frame_rgb: np.ndarray,
        timestamp_sec: float | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        assert self.person_detector is not None and self.person_tracker is not None
        frame_h, frame_w, _ = frame_rgb.shape
        ts = time.monotonic() if timestamp_sec is None else float(timestamp_sec)
        # Full-frame inference uses the shared runner; YOLO in this worker owns its CPU model.
        parallel_cpu_detection = self._combines_tracking_and_behavior and self.runner.device_label == "cpu"
        lock = nullcontext() if parallel_cpu_detection else self.infer_lock
        with self._track_lock:
            with lock:
                t0 = time.perf_counter()
                dets = self.person_detector.detect(frame_rgb)
                tracks = self.person_tracker.update(dets)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            self._recent_tracks.append(list(tracks))
            self._last_track_ts = ts
            if self.roi_cropper is not None and len(tracks) >= 2:
                active_t = [t for t in tracks if int(t.time_since_update) <= 1]
                dist_ratio = max(0.75, float(self.config.detection.interaction_distance_ratio))
                have_history = len(self._recent_tracks) >= 2
                for i, a in enumerate(active_t):
                    ba = a.as_xyxy()
                    for j in range(i + 1, len(active_t)):
                        b = active_t[j]
                        if (have_history or int(a.hits) >= 2 or int(b.hits) >= 2) and are_boxes_interacting(
                            ba, b.as_xyxy(), distance_ratio=dist_ratio
                        ):
                            bb = b.as_xyxy()
                            self._recent_fight_clinch_boxes.append((
                                ts,
                                (
                                    float(min(ba[0], bb[0])),
                                    float(min(ba[1], bb[1])),
                                    float(max(ba[2], bb[2])),
                                    float(max(ba[3], bb[3])),
                                ),
                            ))
            observed = (
                self.person_tracker.observed_detections()
                if self._warn_in_zone
                else None
            )
        if observed is not None:
            # Test zone entry against this frame's observed feet, since smoothing can lag a fast step.
            tracks_meta = self._serialize_tracks(tracks, frame_w, frame_h, observed=observed)
        else:
            matched_kpts = PoseBehaviorAnalyzer.match_keypoints(tracks, dets)
            tracks_meta = self._serialize_tracks(tracks, frame_w, frame_h, matched_kpts=matched_kpts)
        if self.pose_analyzer is not None:
            shoplifting_enabled = SHOPLIFTING_LABEL in self._alert_classes
            zone = self.spec.shoplifting_zone if shoplifting_enabled else None
            zone_pixels = None
            if zone is not None:
                x1, y1, x2, y2 = zone
                zone_pixels = (x1 * frame_w, y1 * frame_h, x2 * frame_w, y2 * frame_h)
            pose_scores = self.pose_analyzer.update(
                ts, tracks, dets,
                shoplifting_zone=zone_pixels,
                require_shoplifting_zone=(self._scoped_shoplifting if shoplifting_enabled else True),
            )
            top_cls: str | None = None
            top_alert_score = 0.0
            for cls_name in self._alert_classes:
                val = float(pose_scores.get(cls_name, 0.0))
                if val > top_alert_score:
                    top_alert_score = val
                    top_cls = cls_name
            threshold = self.smoother.confidence_threshold
            with self._state_lock:
                for cls_name, score in pose_scores.items():
                    self._pose_peak_scores[cls_name] = max(
                        float(self._pose_peak_scores.get(cls_name, 0.0)),
                        float(score),
                    )
                if (
                    top_cls is not None
                    and top_alert_score >= threshold
                    and top_alert_score >= self._peak_pose_score_max
                ):
                    self._peak_pose_score_max = top_alert_score
                    self._peak_pose_label = top_cls
                    self._peak_pose_ts = ts
                    self._peak_pose_frame_rgb = frame_rgb.copy()
                    self._peak_pose_tracks = list(tracks_meta)
        return tracks_meta, latency_ms

    def _collect_fighting_eligible_tracks(
        self,
        recent_tracks: Sequence[Sequence[TrackedPerson]] | None = None,
    ) -> tuple[set[int], set[tuple[int, int]]]:
        """Identify confirmed person tracks and pairs that co-occur at interacting distance."""
        if recent_tracks is None:
            with self._track_lock:
                recent = [list(frame_tracks) for frame_tracks in self._recent_tracks]
        else:
            recent = [list(frame_tracks) for frame_tracks in recent_tracks]
        frame_counts: dict[int, int] = {}
        max_hits: dict[int, int] = {}
        for frame_tracks in recent:
            for trk in frame_tracks:
                tid = int(trk.track_id)
                frame_counts[tid] = frame_counts.get(tid, 0) + 1
                max_hits[tid] = max(max_hits.get(tid, 0), int(trk.hits))

        require_multi = len(recent) >= 2
        confirmed_tids = {
            tid
            for tid in frame_counts
            if not require_multi or frame_counts[tid] >= 2 or max_hits[tid] >= 2
        }

        dist_ratio = max(0.75, float(self.config.detection.interaction_distance_ratio))
        interacting_pairs: set[tuple[int, int]] = set()
        for frame_tracks in recent:
            active_tracks = [t for t in frame_tracks if int(t.time_since_update) <= 1]
            for i, a in enumerate(active_tracks):
                box_a = a.as_xyxy()
                for j in range(i + 1, len(active_tracks)):
                    b = active_tracks[j]
                    if (
                        (not require_multi or int(a.track_id) in confirmed_tids or int(b.track_id) in confirmed_tids)
                        and are_boxes_interacting(box_a, b.as_xyxy(), distance_ratio=dist_ratio)
                    ):
                        lo, hi = sorted((int(a.track_id), int(b.track_id)))
                        interacting_pairs.add((lo, hi))

        return confirmed_tids, interacting_pairs

    def _infer_clip(
        self,
        clip_rgb: np.ndarray,
        clip_end: float | None = None,
    ) -> _BehaviorPrediction:
        _, frame_h, frame_w, _ = clip_rgb.shape
        self._shoplifting_roi_scores = {}
        if self.roi_cropper is not None:
            fallback_tracks_meta: list[dict[str, Any]] = []
            with self._track_lock:
                recent_snapshot = [list(frame_tracks) for frame_tracks in self._recent_tracks]
            track_envelopes = self._collect_track_envelopes(recent_snapshot)
            if (not track_envelopes and self.person_detector is not None and self.person_tracker is not None
                    and (clip_end is None or self.spec.shoplifting_zone is None)):
                fallback_tracks_meta, _ = self._track_frame(clip_rgb[-1], timestamp_sec=clip_end)
                with self._track_lock:
                    recent_snapshot = [list(frame_tracks) for frame_tracks in self._recent_tracks]
                track_envelopes = self._collect_track_envelopes(recent_snapshot)
            rois = self.roi_cropper.build_rois_from_envelopes(clip_rgb, track_envelopes)
            if clip_end is not None:
                self._add_shoplifting_roi(clip_rgb, clip_end, track_envelopes, rois)
            batch = np.stack([self.runner.preprocessor(r.clip_rgb).numpy() for r in rois], axis=0)
            with self.infer_lock:
                t0 = time.perf_counter()
                probs_batch = np.array(self.runner.predict_proba(batch), dtype=np.float64)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            classes = self.runner.class_mapping.classes
            confirmed_tids, interacting_pairs = self._collect_fighting_eligible_tracks(recent_snapshot)
            any_roi_can_fight = False
            for r_idx, roi in enumerate(rois):
                if self._scoped_shoplifting and SHOPLIFTING_LABEL in classes:
                    if not roi.is_full_frame_fallback and len(roi.track_ids) == 1:
                        self._shoplifting_roi_scores[roi.track_ids[0]] = (roi.roi_id, probs_batch[r_idx].copy())
                confirmed_in_roi = {int(tid) for tid in roi.track_ids if int(tid) in confirmed_tids}
                roi_tids = {int(tid) for tid in roi.track_ids}
                roi_can_fight = (
                    not roi.is_full_frame_fallback
                    and len(roi_tids) >= 2
                    and bool(confirmed_in_roi)
                    and any(a in roi_tids and b in roi_tids for a, b in interacting_pairs)
                )
                if not roi_can_fight and not roi.is_full_frame_fallback and roi.track_ids:
                    with self._track_lock:
                        ref_ts = float(clip_end) if clip_end is not None else self._last_track_ts
                        clinch_snapshot = list(self._recent_fight_clinch_boxes)
                    rx1, ry1, rx2, ry2 = roi.bbox_xyxy
                    rcx, rcy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
                    r_area = max(1.0, float((rx2 - rx1) * (ry2 - ry1)))
                    for c_ts, (cx1, cy1, cx2, cy2) in clinch_snapshot:
                        if 0.0 <= (ref_ts - c_ts) <= 4.0:
                            iw = max(0.0, min(rx2, cx2) - max(rx1, cx1))
                            ih = max(0.0, min(ry2, cy2) - max(ry1, cy1))
                            inter = iw * ih
                            c_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
                            iou = inter / max(1.0, r_area + c_area - inter)
                            if iou >= 0.12 or (cx1 <= rcx <= cx2 and cy1 <= rcy <= cy2):
                                roi_can_fight = True
                                break
                if roi_can_fight:
                    any_roi_can_fight = True
                elif "fighting" in classes:
                    probs_batch[r_idx] = suppress_label_probability(
                        probs_batch[r_idx], classes, "fighting", "normal"
                    )
                if SHOPLIFTING_LABEL in classes:
                    if SHOPLIFTING_LABEL not in self._alert_classes:
                        self._fold_shoplifting_into_normal(probs_batch[r_idx], classes)
                    elif self._scoped_shoplifting:
                        self._remove_shoplifting_score(probs_batch[r_idx], classes)
            self._last_clip_allows_fighting = any_roi_can_fight

            alert_classes = (
                self.event_detector.alert_classes
                if self._scoped_shoplifting
                else (self.spec.alert_classes or ["fighting"])
            )
            alerts = [classes.index(c) for c in alert_classes if c in classes]
            idx = (
                int(np.argmax(np.max(probs_batch[:, alerts], axis=1)))
                if alerts
                else int(np.argmax(np.max(probs_batch, axis=1)))
            )
            rois_meta: list[dict[str, Any]] = []
            for r_idx, roi in enumerate(rois):
                r_probs = probs_batch[r_idx]
                top_cls_idx = int(np.argmax(r_probs))
                label = str(classes[top_cls_idx])
                if self._scoped_shoplifting and (
                    label == SHOPLIFTING_LABEL or r_probs[top_cls_idx] < self.smoother.confidence_threshold
                ):
                    label = self.smoother.uncertain_label
                x1, y1, x2, y2 = roi.bbox_xyxy
                rois_meta.append(
                    {
                        **roi.to_metadata(),
                        "bbox_norm": [
                            round(max(0.0, min(1.0, x1 / max(1, frame_w))), 4),
                            round(max(0.0, min(1.0, y1 / max(1, frame_h))), 4),
                            round(max(0.0, min(1.0, x2 / max(1, frame_w))), 4),
                            round(max(0.0, min(1.0, y2 / max(1, frame_h))), 4),
                        ],
                        "label": label,
                        "confidence": round(float(r_probs[top_cls_idx]), 4),
                    }
                )
            return probs_batch[idx], latency_ms, rois_meta, fallback_tracks_meta

        self._last_clip_allows_fighting = True
        preprocessor = self.runner.preprocessor
        clip_tensor = (
            preprocessor(clip_rgb, preserve_full_frame=True) if self._preserve_full_frame else preprocessor(clip_rgb)
        )
        tensor = clip_tensor.unsqueeze(0).numpy()
        with self.infer_lock:
            t0 = time.perf_counter()
            probs = self.runner.predict_proba(tensor)[0]
            latency_ms = (time.perf_counter() - t0) * 1000.0
        return probs, latency_ms, [], []

    def status(self) -> CameraRuntimeStatus:
        with self._state_lock:
            label = self._last_label
            confidence = self._last_conf
            if self._warning_zone_confidence is not None and label != "fighting":
                label = WARNING_ZONE_LABEL
                confidence = self._warning_zone_confidence
            return CameraRuntimeStatus(
                camera_id=self.spec.camera_id,
                source=self.safe_source,
                running=self._running,
                decoder=self.reader.active_decoder,
                backend=self.spec.detector_backend if self._tracking_only and self._warn_in_zone else self.runner.backend_name,
                roi_tracking_enabled=self.person_tracker is not None,
                camera_fps=round(self.reader.get_measured_fps(), 2),
                last_label=label,
                last_confidence=confidence,
                last_latency_ms=self._last_latency_ms,
                inferences_count=self._inferences_count,
                events_count=self._events_count,
                reconnect_count=self.reader.reconnect_count,
                analysis_mode=self.analysis_mode,
                persons_count=self._persons_count,
                last_tracks=list(self._last_tracks),
                last_error=self._last_error,
                last_probs=dict(self._last_probs),
                last_rois=list(self._last_rois),
                last_inference_at=self._last_inference_at,
                last_alert_at=self._last_alert_at,
                alert_classes=(
                    [*self._alert_classes, WARNING_ZONE_LABEL]
                    if self._combines_zone_and_behavior and WARNING_ZONE_LABEL not in self._alert_classes
                    else list(self._alert_classes)
                ),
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
        verifier_device = config.detection.device if "cuda" in runner.device_label else "cpu"
        self._person_verifier: BasePersonVerifier | None = build_person_verifier(
            config.realtime.warning_zone_verifier_model,
            device=verifier_device,
            min_person_conf=config.realtime.warning_zone_verifier_min_conf,
        )

    def add_camera(self, spec: CameraSpec, replace_if_exists: bool = False) -> CameraRuntimeStatus:
        with self._lock:
            existing = self._workers.get(spec.camera_id)
            if existing is not None and not replace_if_exists:
                raise ServiceError(f"Camera '{spec.camera_id}' is already registered.")
            if existing is None and len(self._workers) >= self.max_cameras:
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
                person_verifier=self._person_verifier,
            )
            if existing is not None:
                existing.stop()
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
