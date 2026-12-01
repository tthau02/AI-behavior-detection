"""Multi-camera RTSP/NVDEC orchestrator sharing a single GPU inference runner cleanly."""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from core.config import AppConfig, DetectionTrackingConfig
from core.constants import SHOPLIFTING_LABEL
from core.exceptions import ServiceError
from core.logging import get_logger
from inference.accelerators import BaseInferenceRunner
from inference.postprocess import EventDetector, PredictionSmoother, suppress_label_probability
from inference.stream_reader import ThreadedStreamReader
from services.event_bus import EventPublisher, InMemoryEventBus
from tracking.bytetrack import ByteTracker, TrackedPerson, are_boxes_interacting
from tracking.detector import BasePersonDetector, build_person_detector
from tracking.pose_behavior import PoseBehaviorAnalyzer, ShopliftingZone
from tracking.roi import InteractionROI, InteractionROICropper
from utils.privacy import redact_stream_url

logger = get_logger(__name__)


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
        alert_classes = spec.alert_classes or list(config.realtime.alert_classes)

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
        self.analysis_mode = (
            spec.analysis_mode if spec.analysis_mode in ("person_tracking", "behavior") else "behavior"
        )
        self.roi_cropper: InteractionROICropper | None = None
        self.person_detector: BasePersonDetector | None = None
        self.person_tracker: ByteTracker | None = None
        self.pose_analyzer: PoseBehaviorAnalyzer | None = None
        det_cfg = DetectionTrackingConfig(
            enabled=True,
            detector_backend=spec.detector_backend,
            yolo_model=config.detection.yolo_model,
            person_conf_threshold=config.detection.person_conf_threshold,
            person_iou_threshold=config.detection.person_iou_threshold,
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
        use_roi_tracking = spec.roi_tracking_enabled or spec.shoplifting_zone is not None
        if self.analysis_mode == "person_tracking" or use_roi_tracking:
            self.person_detector = build_person_detector(det_cfg)
            self.person_tracker = ByteTracker(
                high_thresh=det_cfg.tracker_high_thresh,
                low_thresh=det_cfg.tracker_low_thresh,
                match_iou=det_cfg.tracker_match_iou,
                max_age=det_cfg.tracker_max_age,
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
        )

        self._running = False
        self._last_label = "tracking" if self.analysis_mode == "person_tracking" else config.realtime.uncertain_label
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
        self._recent_tracks: deque[list[TrackedPerson]] = deque(maxlen=8)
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
        track_zone = self.spec.shoplifting_zone is not None and SHOPLIFTING_LABEL in self._alert_classes
        realtime = self.config.realtime
        if track_zone:
            track_interval_sec = realtime.shoplifting_pose_sample_interval_sec
        last_track = 0.0
        last_track_frame_index = -1
        last_clip_frame_index = -1
        last_reconnect_count = self.reader.reconnect_count
        last_infer = 0.0
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if self.analysis_mode == "person_tracking":
                    if (now - last_infer) >= self.spec.inference_interval_sec:
                        pkt = self.reader.get_latest_frame()
                        if pkt is not None:
                            frame_rgb = cv2.cvtColor(pkt.frame_bgr, cv2.COLOR_BGR2RGB)
                            tracks_meta, latency_ms = self._track_frame(frame_rgb, timestamp_sec=now)
                            last_infer = time.monotonic()
                            now_iso = datetime.now(timezone.utc).isoformat()
                            max_conf = max((float(t["confidence"]) for t in tracks_meta), default=0.0)
                            with self._state_lock:
                                self._last_label = "tracking"
                                self._last_conf = round(max_conf, 4)
                                self._last_latency_ms = round(latency_ms, 3)
                                self._last_tracks = list(tracks_meta)
                                self._persons_count = len(tracks_meta)
                                self._last_rois = []
                                self._last_probs = {}
                                self._last_inference_at = now_iso
                                self._inferences_count += 1
                else:
                    if (
                        self.person_detector is not None
                        and self.person_tracker is not None
                        and (now - last_track) >= track_interval_sec
                    ):
                        reconnected = self.reader.reconnect_count != last_reconnect_count
                        if reconnected:
                            last_reconnect_count = self.reader.reconnect_count
                            self._recent_tracks.clear()
                            if self.pose_analyzer is not None:
                                self.pose_analyzer.reset()
                            self._shoplifting_confirmations.clear()
                            self._reported_shoplifting.clear()
                        if track_zone and not reconnected:
                            packets = self.reader.get_recent_tracking_frames(
                                last_track_frame_index,
                                sample_interval_sec=realtime.shoplifting_pose_sample_interval_sec,
                                max_age_sec=realtime.shoplifting_pose_backfill_sec,
                                max_samples=realtime.shoplifting_pose_samples_per_cycle,
                            )
                        else:
                            latest = self.reader.get_latest_frame()
                            packets = [latest] if latest is not None and latest.frame_index != last_track_frame_index else []
                        for pkt in packets:
                            frame_rgb = cv2.cvtColor(pkt.frame_bgr, cv2.COLOR_BGR2RGB)
                            tracks_meta, _ = self._track_frame(frame_rgb, timestamp_sec=pkt.timestamp)
                            last_track_frame_index = pkt.frame_index
                        if packets:
                            last_track = time.monotonic()
                            with self._state_lock:
                                self._last_tracks = list(tracks_meta)
                                self._persons_count = len(tracks_meta)

                    urgent_pose = (
                        self._has_urgent_pose_alert()
                        and self._last_label not in self._alert_classes
                        and (now - last_infer) >= track_interval_sec
                    )
                    due = urgent_pose or (now - last_infer) >= self.spec.inference_interval_sec
                    if due and (not track_zone or last_track_frame_index > last_clip_frame_index):
                        sampled = self.reader.sample_time_window(
                            window_duration_sec=self.spec.clip_duration_sec,
                            num_frames=prep.num_frames,
                            pad_mode=prep.pad_mode,
                            end_frame_index=last_track_frame_index if track_zone else None,
                        )
                        if sampled is not None:
                            last_clip_frame_index = last_track_frame_index
                            clip_rgb, _, _, clip_end = sampled
                            probs, latency_ms, rois_meta, fallback_tracks_meta = self._infer_clip(clip_rgb, clip_end)
                            last_infer = time.monotonic()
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

                            evt = self.event_detector.evaluate(
                                predicted_label=pred_lbl,
                                confidence=conf,
                                probabilities=prob_dict,
                                timestamp_sec=last_infer,
                                source=self.safe_source,
                            )
                            suspect = self._confirm_shoplifting(clip_end, last_infer)
                            reported_track_id = None
                            if evt is None and suspect is not None:
                                evt = self._shoplifting_detector.evaluate(
                                    predicted_label=SHOPLIFTING_LABEL,
                                    confidence=suspect.confidence,
                                    probabilities=suspect.probabilities,
                                    timestamp_sec=last_infer,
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
                                    and (last_infer - peak_ts) <= max(2.0, self.spec.clip_duration_sec)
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
            if self.roi_cropper is not None and not fighting_allowed:
                fused = suppress_label_probability(fused, classes, "fighting", "normal")
            elif fused[f_idx] >= self.config.realtime.fighting_pose_min_model_score:
                self._boost_class_probability(fused, f_idx, float(pose_scores.get("fighting", 0.0)))

        if SHOPLIFTING_LABEL in classes:
            if self._scoped_shoplifting:
                self._remove_shoplifting_score(fused, classes)
            else:
                s_idx = classes.index(SHOPLIFTING_LABEL)
                self._boost_class_probability(fused, s_idx, float(pose_scores.get(SHOPLIFTING_LABEL, 0.0)))

        pred_lbl, _, conf, _, prob_dict = self.smoother.update(fused)
        if self._scoped_shoplifting and pred_lbl == SHOPLIFTING_LABEL:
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
            for trk in tracks_meta:
                bbox = trk.get("bbox_norm")
                if not bbox or len(bbox) != 4:
                    continue
                tx1 = int(round(float(bbox[0]) * frame_w))
                ty1 = int(round(float(bbox[1]) * frame_h))
                tx2 = int(round(float(bbox[2]) * frame_w))
                ty2 = int(round(float(bbox[3]) * frame_h))
                if tx2 > tx1 and ty2 > ty1:
                    cv2.rectangle(bgr, (tx1, ty1), (tx2, ty2), (255, 190, 40), 2)
                    cv2.putText(
                        bgr,
                        f"#{trk.get('track_id', 0)}",
                        (tx1, max(18, ty1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (255, 220, 120),
                        2,
                        cv2.LINE_AA,
                    )
            for roi in rois_meta:
                if roi.get("is_full_frame_fallback"):
                    continue
                x1, y1, x2, y2 = [int(v) for v in roi.get("bbox_xyxy", (0, 0, 0, 0))]
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 68, 255), 3)
            if alert_label == SHOPLIFTING_LABEL and self.spec.shoplifting_zone is not None:
                left, top, right, bottom = self.spec.shoplifting_zone
                p1 = (round(left * (frame_w - 1)), round(top * (frame_h - 1)))
                p2 = (round(right * (frame_w - 1)), round(bottom * (frame_h - 1)))
                zone_color = (36, 191, 251)
                cv2.rectangle(bgr, p1, p2, zone_color, 3)
                cv2.putText(bgr, "Vung dat do", (p1[0], max(18, p1[1] - 6)),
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
    ) -> list[dict[str, Any]]:
        w = max(1, int(frame_w))
        h = max(1, int(frame_h))
        serialized: list[dict[str, Any]] = []
        for trk in tracks:
            entry: dict[str, Any] = {
                "track_id": int(trk.track_id),
                "bbox_norm": [
                    round(max(0.0, min(1.0, trk.x1 / w)), 4),
                    round(max(0.0, min(1.0, trk.y1 / h)), 4),
                    round(max(0.0, min(1.0, trk.x2 / w)), 4),
                    round(max(0.0, min(1.0, trk.y2 / h)), 4),
                ],
                "confidence": round(float(trk.confidence), 4),
                "hits": int(trk.hits),
                "time_since_update": int(trk.time_since_update),
                "label": "person",
            }
            if matched_kpts is not None:
                kpts = matched_kpts.get(trk.track_id)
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
        with self.infer_lock:
            t0 = time.perf_counter()
            dets = self.person_detector.detect(frame_rgb)
            tracks = self.person_tracker.update(dets)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        self._recent_tracks.append(list(tracks))
        matched_kpts = PoseBehaviorAnalyzer.match_keypoints(tracks, dets)
        tracks_meta = self._serialize_tracks(tracks, frame_w, frame_h, matched_kpts=matched_kpts)
        if self.pose_analyzer is not None:
            zone = self.spec.shoplifting_zone
            zone_pixels = None
            if zone is not None:
                x1, y1, x2, y2 = zone
                zone_pixels = (x1 * frame_w, y1 * frame_h, x2 * frame_w, y2 * frame_h)
            pose_scores = self.pose_analyzer.update(
                ts, tracks, dets,
                shoplifting_zone=zone_pixels,
                require_shoplifting_zone=self._scoped_shoplifting,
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

    def _collect_fighting_eligible_tracks(self) -> tuple[set[int], set[tuple[int, int]]]:
        """Identify confirmed person tracks and pairs that co-occur at interacting distance."""
        recent = list(self._recent_tracks)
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
            active_confirmed = [
                t
                for t in frame_tracks
                if int(t.track_id) in confirmed_tids and int(t.time_since_update) <= 1
            ]
            for i, a in enumerate(active_confirmed):
                box_a = a.as_xyxy()
                for j in range(i + 1, len(active_confirmed)):
                    b = active_confirmed[j]
                    if are_boxes_interacting(box_a, b.as_xyxy(), distance_ratio=dist_ratio):
                        lo, hi = sorted((int(a.track_id), int(b.track_id)))
                        interacting_pairs.add((lo, hi))

        return confirmed_tids, interacting_pairs

    def _infer_clip(
        self,
        clip_rgb: np.ndarray,
        clip_end: float | None = None,
    ) -> tuple[np.ndarray, float, list[dict[str, Any]], list[dict[str, Any]]]:
        _, frame_h, frame_w, _ = clip_rgb.shape
        self._shoplifting_roi_scores = {}
        if self.roi_cropper is not None:
            fallback_tracks_meta: list[dict[str, Any]] = []
            track_envelopes = self._collect_track_envelopes(self._recent_tracks)
            if (not track_envelopes and self.person_detector is not None and self.person_tracker is not None
                    and (clip_end is None or self.spec.shoplifting_zone is None)):
                fallback_tracks_meta, _ = self._track_frame(clip_rgb[-1], timestamp_sec=clip_end)
                track_envelopes = self._collect_track_envelopes(self._recent_tracks)
            rois = self.roi_cropper.build_rois_from_envelopes(clip_rgb, track_envelopes)
            if clip_end is not None:
                self._add_shoplifting_roi(clip_rgb, clip_end, track_envelopes, rois)
            batch = np.stack([self.runner.preprocessor(r.clip_rgb).numpy() for r in rois], axis=0)
            with self.infer_lock:
                t0 = time.perf_counter()
                probs_batch = np.array(self.runner.predict_proba(batch), dtype=np.float64)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            classes = self.runner.class_mapping.classes
            confirmed_tids, interacting_pairs = self._collect_fighting_eligible_tracks()
            any_roi_can_fight = False
            for r_idx, roi in enumerate(rois):
                if self._scoped_shoplifting and SHOPLIFTING_LABEL in classes:
                    if not roi.is_full_frame_fallback and len(roi.track_ids) == 1:
                        self._shoplifting_roi_scores[roi.track_ids[0]] = (roi.roi_id, probs_batch[r_idx].copy())
                confirmed_in_roi = {int(tid) for tid in roi.track_ids if int(tid) in confirmed_tids}
                roi_can_fight = (
                    not roi.is_full_frame_fallback
                    and len(confirmed_in_roi) >= 2
                    and any(a in confirmed_in_roi and b in confirmed_in_roi for a, b in interacting_pairs)
                )
                if roi_can_fight:
                    any_roi_can_fight = True
                elif "fighting" in classes:
                    probs_batch[r_idx] = suppress_label_probability(
                        probs_batch[r_idx], classes, "fighting", "normal"
                    )
                if self._scoped_shoplifting and SHOPLIFTING_LABEL in classes:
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
        tensor = self.runner.preprocessor(clip_rgb).unsqueeze(0).numpy()
        with self.infer_lock:
            t0 = time.perf_counter()
            probs = self.runner.predict_proba(tensor)[0]
            latency_ms = (time.perf_counter() - t0) * 1000.0
        return probs, latency_ms, [], []

    def status(self) -> CameraRuntimeStatus:
        with self._state_lock:
            return CameraRuntimeStatus(
                camera_id=self.spec.camera_id,
                source=self.safe_source,
                running=self._running,
                decoder=self.reader.active_decoder,
                backend=self.runner.backend_name,
                roi_tracking_enabled=self.roi_cropper is not None or self.analysis_mode == "person_tracking",
                camera_fps=round(self.reader.get_measured_fps(), 2),
                last_label=self._last_label,
                last_confidence=self._last_conf,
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
                alert_classes=list(self._alert_classes),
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

    def add_camera(self, spec: CameraSpec, replace_if_exists: bool = False) -> CameraRuntimeStatus:
        with self._lock:
            if spec.camera_id in self._workers:
                if not replace_if_exists:
                    raise ServiceError(f"Camera '{spec.camera_id}' is already registered.")
                existing = self._workers.pop(spec.camera_id)
                existing.stop()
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
