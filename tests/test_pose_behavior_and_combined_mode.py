"""Tests for PoseBehaviorAnalyzer and combined tracking + behavior worker mode."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import cv2
import pytest
from pydantic import ValidationError

from core.config import AppConfig, AugmentationConfig, PreprocessingConfig
from core.constants import WARNING_ZONE_LABEL, WARNING_ZONE_MODE
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from inference.accelerators import BaseInferenceRunner
from inference.stream_reader import FramePacket, ThreadedStreamReader
from services.api import CameraCreateRequest, CameraWarningPolygonRequest
from services.camera_manager import CameraSpec, _CameraWorker
from services.event_bus import InMemoryEventBus
from tracking.bytetrack import TrackedPerson
from tracking.detector import BasePersonDetector, Detection
from tracking.pose_behavior import (
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    PoseBehaviorAnalyzer,
)


def _make_keypoints(**overrides: tuple[float, float, float]) -> tuple[tuple[float, float, float], ...]:
    pts = [(0.0, 0.0, 0.0) for _ in range(17)]
    name_to_idx = {
        "l_shoulder": L_SHOULDER,
        "r_shoulder": R_SHOULDER,
        "l_wrist": L_WRIST,
        "r_wrist": R_WRIST,
        "l_hip": L_HIP,
        "r_hip": R_HIP,
        "l_knee": L_KNEE,
        "r_knee": R_KNEE,
        "l_ankle": L_ANKLE,
        "r_ankle": R_ANKLE,
    }
    for name, val in overrides.items():
        pts[name_to_idx[name]] = val
    return tuple(pts)


def _trk(track_id: int, x1: float, y1: float, x2: float, y2: float, confidence: float = 0.90) -> TrackedPerson:
    return TrackedPerson(
        track_id=track_id,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        confidence=confidence,
        hits=3,
        time_since_update=0,
        vx=0.0,
        vy=0.0,
    )


def test_pose_analyzer_detects_fighting_and_falling_without_seated_false_positive() -> None:
    analyzer = PoseBehaviorAnalyzer()

    # Frame 0..3: Two close people; Person #1 throws punch #1, guards, then throws punch #2 toward Person #2
    p1_boxes = [
        (100.0, 100.0, 170.0, 240.0),
        (102.0, 100.0, 172.0, 240.0),
        (104.0, 100.0, 174.0, 240.0),
        (106.0, 100.0, 176.0, 240.0),
    ]
    wrists = [(135.0, 145.0, 0.9), (195.0, 140.0, 0.9), (140.0, 144.0, 0.9), (198.0, 140.0, 0.9)]
    fight_scores: list[float] = []
    for step in range(4):
        bx = p1_boxes[step]
        trk1 = _trk(1, bx[0], bx[1], bx[2], bx[3], confidence=0.92)
        trk2 = _trk(2, 180.0, 102.0, 245.0, 242.0, confidence=0.90)
        k1 = _make_keypoints(
            l_shoulder=(bx[0] + 20, 130.0, 0.9),
            r_shoulder=(bx[0] + 50, 130.0, 0.9),
            r_wrist=wrists[step],
            l_hip=(bx[0] + 25, 180.0, 0.9),
            r_hip=(bx[0] + 45, 180.0, 0.9),
        )
        k2 = _make_keypoints(
            l_shoulder=(195.0, 132.0, 0.9),
            r_shoulder=(230.0, 132.0, 0.9),
            l_hip=(200.0, 182.0, 0.9),
            r_hip=(225.0, 182.0, 0.9),
        )
        dets = [
            Detection(x1=bx[0], y1=bx[1], x2=bx[2], y2=bx[3], confidence=0.92, keypoints=k1),
            Detection(x1=180.0, y1=102.0, x2=245.0, y2=242.0, confidence=0.90, keypoints=k2),
        ]
        scores = analyzer.update(step * 0.25, [trk1, trk2], dets)
        fight_scores.append(scores["fighting"])

    assert max(fight_scores) >= 0.80

    # Seated office worker with horizontal-ish upper box & occluded lower legs should NOT trigger falling
    analyzer.reset()
    seated_scores: list[float] = []
    for step in range(4):
        trk_sit = _trk(10, 300.0, 200.0, 420.0, 280.0, confidence=0.91)
        k_sit = _make_keypoints(
            l_shoulder=(320.0, 220.0, 0.9),
            r_shoulder=(390.0, 222.0, 0.9),
            l_hip=(330.0, 265.0, 0.9),
            r_hip=(375.0, 265.0, 0.9),
        )
        det_sit = Detection(x1=300.0, y1=200.0, x2=420.0, y2=280.0, confidence=0.91, keypoints=k_sit)
        seated_scores.append(analyzer.update(step * 0.25, [trk_sit], [det_sit])["falling"])

    assert max(seated_scores) < 0.30

    # Wide close-up upright desk worker (width > 1.45*height, knee visible, vertical torso) MUST NOT trigger falling
    analyzer.reset()
    wide_upright_scores: list[float] = []
    for step in range(4):
        trk_wide = _trk(12, 20.0, 260.0, 1140.0, 990.0, confidence=0.90)  # wide box ~1120x730 (ratio 1.53)
        k_wide = _make_keypoints(
            l_shoulder=(470.0, 620.0, 0.99),
            r_shoulder=(95.0, 670.0, 0.97),
            l_hip=(560.0, 980.0, 0.93),
            r_hip=(310.0, 1020.0, 0.85),
            l_knee=(890.0, 990.0, 0.50),
        )
        det_wide = Detection(x1=20.0, y1=260.0, x2=1140.0, y2=990.0, confidence=0.90, keypoints=k_wide)
        wide_upright_scores.append(analyzer.update(step * 0.2, [trk_wide], [det_wide])["falling"])

    assert max(wide_upright_scores) == 0.0

    # Fallen person with horizontal torso and visible knees/ankles triggers falling (>= 0.80)
    analyzer.reset()
    fall_scores: list[float] = []
    for step in range(4):
        trk_fall = _trk(11, 100.0, 320.0, 290.0, 395.0, confidence=0.90)
        k_fall = _make_keypoints(
            l_shoulder=(120.0, 355.0, 0.9),
            r_shoulder=(125.0, 365.0, 0.9),
            l_hip=(205.0, 358.0, 0.9),
            r_hip=(208.0, 366.0, 0.9),
            l_knee=(245.0, 362.0, 0.85),
            l_ankle=(280.0, 365.0, 0.85),
        )
        det_fall = Detection(x1=100.0, y1=320.0, x2=290.0, y2=395.0, confidence=0.90, keypoints=k_fall)
        fall_scores.append(analyzer.update(step * 0.25, [trk_fall], [det_fall])["falling"])

    assert max(fall_scores) >= 0.82

    # Post-action calm frame right after fighting MUST immediately drop (< 0.50) so calm face isn't captured
    analyzer.reset()
    for step in range(3):
        a = _trk(20, 100.0, 100.0, 210.0, 260.0)
        b = _trk(21, 200.0, 100.0, 310.0, 260.0)
        ka = _make_keypoints(
            l_shoulder=(130.0, 140.0, 0.9),
            r_shoulder=(155.0, 140.0, 0.9),
            r_wrist=(215.0 + step * 5.0, 150.0, 0.95),
            l_hip=(135.0, 200.0, 0.9),
            r_hip=(155.0, 200.0, 0.9),
        )
        kb = _make_keypoints(
            l_shoulder=(255.0, 140.0, 0.9),
            r_shoulder=(280.0, 140.0, 0.9),
            l_wrist=(215.0 - step * 5.0, 150.0, 0.95),
            l_hip=(255.0, 200.0, 0.9),
            r_hip=(275.0, 200.0, 0.9),
        )
        da = Detection(x1=100.0, y1=100.0, x2=210.0, y2=260.0, confidence=0.92, keypoints=ka)
        db = Detection(x1=200.0, y1=100.0, x2=310.0, y2=260.0, confidence=0.92, keypoints=kb)
        active_fight = analyzer.update(step * 0.2, [a, b], [da, db])["fighting"]
    assert active_fight >= 0.83

    calm_k1 = _make_keypoints(
        l_shoulder=(130.0, 140.0, 0.9),
        r_shoulder=(155.0, 140.0, 0.9),
        r_wrist=(140.0, 195.0, 0.95),
        l_hip=(135.0, 200.0, 0.9),
        r_hip=(155.0, 200.0, 0.9),
    )
    calm_k2 = _make_keypoints(
        l_shoulder=(255.0, 140.0, 0.9),
        r_shoulder=(280.0, 140.0, 0.9),
        l_wrist=(265.0, 195.0, 0.95),
        l_hip=(255.0, 200.0, 0.9),
        r_hip=(275.0, 200.0, 0.9),
    )
    post_fight_score = analyzer.update(
        0.6,
        [a, b],
        [
            Detection(x1=100.0, y1=100.0, x2=210.0, y2=260.0, confidence=0.92, keypoints=calm_k1),
            Detection(x1=200.0, y1=100.0, x2=310.0, y2=260.0, confidence=0.92, keypoints=calm_k2),
        ],
    )["fighting"]
    assert post_fight_score < 0.50

    # Mutual punch/fist-clash pose reaches >70% within 2 active frames (~0.4s)
    analyzer.reset()
    clash_scores: list[float] = []
    for step in range(3):
        a = _trk(20, 100.0, 100.0, 210.0, 260.0)
        b = _trk(21, 200.0, 100.0, 310.0, 260.0)
        ka = _make_keypoints(
            l_shoulder=(130.0, 140.0, 0.9),
            r_shoulder=(155.0, 140.0, 0.9),
            r_wrist=(215.0 + step * 5.0, 150.0, 0.95),
            l_hip=(135.0, 200.0, 0.9),
            r_hip=(155.0, 200.0, 0.9),
        )
        kb = _make_keypoints(
            l_shoulder=(255.0, 140.0, 0.9),
            r_shoulder=(280.0, 140.0, 0.9),
            l_wrist=(215.0 - step * 5.0, 150.0, 0.95),
            l_hip=(255.0, 200.0, 0.9),
            r_hip=(275.0, 200.0, 0.9),
        )
        da = Detection(x1=100.0, y1=100.0, x2=210.0, y2=260.0, confidence=0.92, keypoints=ka)
        db = Detection(x1=200.0, y1=100.0, x2=310.0, y2=260.0, confidence=0.92, keypoints=kb)
        clash_scores.append(analyzer.update(step * 0.2, [a, b], [da, db])["fighting"])

    assert max(clash_scores) >= 0.72

    # Calm side-by-side seated office workers with low static wrists must NOT trigger fighting
    analyzer.reset()
    calm_scores: list[float] = []
    for step in range(4):
        c1 = _trk(30, 50.0, 150.0, 150.0, 290.0)
        c2 = _trk(31, 165.0, 152.0, 265.0, 292.0)
        kc1 = _make_keypoints(
            l_shoulder=(75.0, 185.0, 0.9),
            r_shoulder=(120.0, 185.0, 0.9),
            r_wrist=(115.0, 235.0, 0.9),
            l_hip=(85.0, 245.0, 0.9),
            r_hip=(115.0, 245.0, 0.9),
        )
        kc2 = _make_keypoints(
            l_shoulder=(190.0, 187.0, 0.9),
            r_shoulder=(235.0, 187.0, 0.9),
            l_wrist=(200.0, 237.0, 0.9),
            l_hip=(200.0, 247.0, 0.9),
            r_hip=(230.0, 247.0, 0.9),
        )
        dc1 = Detection(x1=50.0, y1=150.0, x2=150.0, y2=290.0, confidence=0.91, keypoints=kc1)
        dc2 = Detection(x1=165.0, y1=152.0, x2=265.0, y2=292.0, confidence=0.91, keypoints=kc2)
        calm_scores.append(analyzer.update(step * 0.25, [c1, c2], [dc1, dc2])["fighting"])

    assert max(calm_scores) < 0.40


class _NeutralRunner(BaseInferenceRunner):
    def __init__(self) -> None:
        super().__init__(
            class_mapping=ClassMapping.from_classes(["normal", "fighting"]),
            preprocessor=VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64, clip_duration_sec=1.0)),
            architecture_name="r3d_18",
            device_label="cpu",
            temperature=1.0,
            recommended_threshold=0.55,
        )
        self.backend_name = "pytorch"

    def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
        n = int(batch_tensor.shape[0])
        return np.tile(np.array([[2.0, -0.2]], dtype=np.float32), (n, 1))


class _CountingPoseDetector(BasePersonDetector):
    def __init__(self) -> None:
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
        self.calls += 1
        # call 1: rest (150), call 2: punch #1 (225), call 3: guard (150), call 4: punch #2 (225)
        x_shift = (1 - (self.calls % 2)) * 75.0
        k1 = _make_keypoints(
            l_shoulder=(120.0, 120.0, 0.9),
            r_shoulder=(150.0, 120.0, 0.9),
            r_wrist=(150.0 + x_shift, 125.0, 0.95),
            l_hip=(125.0, 170.0, 0.9),
            r_hip=(145.0, 170.0, 0.9),
        )
        k2 = _make_keypoints(
            l_shoulder=(195.0, 122.0, 0.9),
            r_shoulder=(225.0, 122.0, 0.9),
            l_hip=(200.0, 172.0, 0.9),
            r_hip=(220.0, 172.0, 0.9),
        )
        return [
            Detection(x1=100.0, y1=90.0, x2=170.0, y2=230.0, confidence=0.92, keypoints=k1),
            Detection(x1=185.0, y1=92.0, x2=245.0, y2=232.0, confidence=0.89, keypoints=k2),
        ]


def test_warning_zone_uses_feet_dwell_and_reentry_and_saves_snapshot(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())
    config = AppConfig()
    config.realtime.warning_zone_presence_sec = 0.8
    config.service.snapshot_dir = str(tmp_path)
    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(camera_id="cam_zone", source=0, analysis_mode=WARNING_ZONE_MODE,
                        warning_zone=(0.25, 0.55, 0.75, 0.8)),
        runner=_NeutralRunner(),
        infer_lock=threading.Lock(),
        publisher=bus,
        config=config,
    )
    assert worker.pose_analyzer is None and worker.roi_cropper is None
    assert worker.status().alert_classes == [WARNING_ZONE_LABEL]
    frame = np.zeros((160, 200, 3), dtype=np.uint8)
    first = {"track_id": 1, "bbox_norm": [0.3, 0.15, 0.5, 0.72], "time_since_update": 0, "confidence": 0.9}
    second = {**first, "track_id": 2, "bbox_norm": [0.55, 0.15, 0.7, 0.72]}
    outside = {**first, "bbox_norm": [0.3, 0.15, 0.5, 0.94]}

    def update(timestamp: float, *tracks: dict) -> float | None:
        return worker._update_warning_zone(frame, list(tracks), timestamp, "2026-12-02T00:00:00Z")

    assert update(0.0, outside) is None
    assert update(1.0, outside) is None
    assert update(2.0, first) is None
    assert update(2.5, first) is None
    assert update(2.6, outside) is None
    assert update(2.9, first, second) is None
    assert update(3.3, first, second) is None
    assert update(3.8, first, second) == 0.9
    assert update(4.2, first, second) == 0.9
    assert {event["track_id"] for event in bus.recent_events()} == {1, 2}
    for event in bus.recent_events():
        assert event["label"] == WARNING_ZONE_LABEL
        assert event["snapshot_available"] is True
        assert (tmp_path / f"{event['event_id']}.jpg").stat().st_size > 0

    assert update(4.3) is None
    assert update(4.5, first) == 0.9
    assert worker.status().events_count == 2
    assert update(5.9, outside) is None
    assert update(6.1, first) is None
    assert update(6.5, first) is None
    assert update(7.0, first) == 0.9
    assert worker.status().events_count == 3


def test_warning_zone_alerts_on_one_buffered_frame_during_fast_crossing(monkeypatch, tmp_path) -> None:
    class CrossingDetector(BasePersonDetector):
        def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
            position = int(frame_rgb[0, 0, 0])
            if position == 40:
                with worker.reader._lock:
                    worker.reader._buffer.extend((frame_packet(2, 48), frame_packet(3, 59)))
            elif position == 59:
                worker.reader._eof_event.set()
            return [Detection(position - 12, 12, position + 12, 72, confidence=0.4)]

    def frame_packet(index: int, position: int) -> FramePacket:
        return FramePacket(10.0 + index / 25, np.full((100, 100, 3), position, dtype=np.uint8), index)

    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: CrossingDetector())
    config = AppConfig()
    config.service.snapshot_dir = str(tmp_path)
    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_zone", source=0, analysis_mode=WARNING_ZONE_MODE,
            warning_zone=(0.475, 0.55, 0.49, 0.8), inference_interval_sec=0.1,
        ),
        runner=_NeutralRunner(),
        infer_lock=threading.Lock(),
        publisher=bus,
        config=config,
    )
    worker.reader._buffer.append(frame_packet(1, 40))
    worker._loop()

    events = bus.recent_events()
    assert len(events) == 1
    event = events[0]
    assert event["label"] == WARNING_ZONE_LABEL
    assert event["consecutive_count"] == 1
    assert event["monotonic_sec"] == frame_packet(2, 48).timestamp
    assert event["tracks"][0]["bbox_norm"] == [0.36, 0.12, 0.6, 0.72]
    assert event["snapshot_available"] is True
    assert (tmp_path / f"{event['event_id']}.jpg").exists()
    status = worker.status()
    assert status.inferences_count == 3
    assert status.last_label == "tracking"


def test_concave_warning_zone_uses_feet_and_draws_polygon_in_snapshot(monkeypatch, tmp_path) -> None:
    zone = {
        "points": [
            {"x": 0.20, "y": 0.20}, {"x": 0.80, "y": 0.20}, {"x": 0.80, "y": 0.40},
            {"x": 0.45, "y": 0.40}, {"x": 0.45, "y": 0.80}, {"x": 0.20, "y": 0.80},
        ]
    }
    request = CameraCreateRequest(camera_id="cam_polygon", source=0, analysis_mode=WARNING_ZONE_MODE, warning_zone=zone)
    assert isinstance(request.warning_zone, CameraWarningPolygonRequest)
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())
    config = AppConfig()
    config.realtime.warning_zone_snapshot_zoom = 1.0
    config.service.snapshot_dir = str(tmp_path)
    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(camera_id="cam_polygon", source=0, analysis_mode=WARNING_ZONE_MODE,
                        warning_zone=request.warning_zone.vertices()),
        runner=_NeutralRunner(), infer_lock=threading.Lock(), publisher=bus, config=config,
    )
    frame = np.full((240, 320, 3), 24, dtype=np.uint8)
    base_track = {"track_id": 1, "bbox_norm": [0.60, 0.17, 0.70, 0.68],
                  "time_since_update": 0, "confidence": 0.9}
    inside = {**base_track, "track_id": 2, "bbox_norm": [0.30, 0.17, 0.40, 0.68]}
    boundary = {**base_track, "track_id": 3, "bbox_norm": [0.40, 0.17, 0.50, 0.68]}
    timestamp_iso = "2026-12-03T00:00:00Z"
    assert worker._update_warning_zone(frame, [base_track], 1.0, timestamp_iso) is None
    assert worker._update_warning_zone(frame, [inside, boundary], 1.1, timestamp_iso) == 0.9

    alerts = {alert["track_id"]: alert for alert in bus.recent_events()}
    assert set(alerts) == {2, 3}
    snapshot = cv2.imread(str(tmp_path / f"{alerts[2]['event_id']}.jpg"))
    assert snapshot is not None
    assert snapshot[140, 144, 2] > 160
    assert snapshot[140, 146, 2] < 100
    assert snapshot[140, 255, 2] < 65
    assert snapshot[23:43, 62:89, 2].max() < 65


def test_warning_zone_api_rejects_crossing_edges() -> None:
    crossing = {"points": [
        {"x": 0.10, "y": 0.10}, {"x": 0.90, "y": 0.85},
        {"x": 0.15, "y": 0.90}, {"x": 0.75, "y": 0.15},
    ]}
    with pytest.raises(ValidationError, match="crossing edges"):
        CameraCreateRequest(camera_id="cam_invalid", source=0, warning_zone=crossing)


def test_full_frame_fighting_and_zone_alerts_run_on_the_same_camera(monkeypatch, tmp_path) -> None:
    model_started = threading.Event()
    finish_model = threading.Event()

    class FullFramePreprocessor(VideoPreprocessor):
        def __call__(self, frames: np.ndarray, *, preserve_full_frame: bool = False):
            assert frames.shape[1:3] == (100, 200)
            tensor = super().__call__(frames, preserve_full_frame=preserve_full_frame)
            # A wide frame has foreground at both outer edges, including outside the warning zone.
            assert tensor[0, 0, :, 0].max().item() > 1.0
            assert tensor[0, 0, :, -1].max().item() > 1.0
            return tensor

    class FightingRunner(_NeutralRunner):
        def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
            model_started.set()
            assert finish_model.wait(5)
            return np.array([[-4.0, 4.0]], dtype=np.float32)

    class DoorDetector(BasePersonDetector):
        def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
            if frame_rgb[-1, 0, 0] == 80:
                return [Detection(140, 20, 180, 78, confidence=0.9)]
            return [Detection(10, 20, 30, 78, confidence=0.9)]

    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: DoorDetector())
    config = AppConfig()
    config.service.snapshot_dir = str(tmp_path)
    runner = FightingRunner()
    runner.preprocessor = FullFramePreprocessor(runner.preprocessor.preprocessing)
    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_combined", source=0, analysis_mode="behavior",
            warning_zone=(0.70, 0.65, 0.90, 0.85), alert_classes=["fighting"],
            roi_tracking_enabled=True, preserve_full_frame=True, min_consecutive_detections=1,
        ),
        runner=runner,
        infer_lock=threading.Lock(),
        publisher=bus,
        config=config,
    )
    fight_frame = np.zeros((100, 200, 3), dtype=np.uint8)
    fight_frame[:30, :30] = 255
    fight_frame[-30:, -30:] = 255
    worker.reader._buffer.append(FramePacket(10.0, fight_frame, 1))
    monkeypatch.setattr(worker.reader, "sample_time_window", lambda **_: (
        np.repeat(fight_frame[None], 8, axis=0), 0.0, 10.0, 10.0,
    ))
    events = bus.subscribe_sync()
    thread = threading.Thread(target=worker._loop)
    thread.start()
    try:
        assert model_started.wait(5)
        entry_frame = np.full((100, 200, 3), 80, dtype=np.uint8)
        with worker.reader._lock:
            worker.reader._buffer.append(FramePacket(10.1, entry_frame, 2))
        entry = events.get(timeout=4)
        assert entry["label"] == WARNING_ZONE_LABEL
        assert entry["snapshot_available"] is True

        finish_model.set()
        fight = events.get(timeout=4)
        assert fight["label"] == "fighting"
        assert fight["rois"] == []
        assert fight["snapshot_available"] is True
        assert worker.status().alert_classes == ["fighting", WARNING_ZONE_LABEL]
    finally:
        finish_model.set()
        worker._stop_event.set()
        thread.join(timeout=5)
        bus.unsubscribe_sync(events)
    assert not thread.is_alive()


def test_full_frame_tracking_runs_without_a_warning_zone(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())
    config = AppConfig()
    config.service.snapshot_dir = str(tmp_path)
    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_no_zone", source=0, analysis_mode="behavior", roi_tracking_enabled=True,
            preserve_full_frame=True, alert_classes=["fighting"],
        ),
        runner=_NeutralRunner(), infer_lock=threading.Lock(), publisher=bus, config=config,
    )
    frame = np.zeros((320, 480, 3), dtype=np.uint8)
    worker.reader._buffer.append(FramePacket(10.0, frame, 1))
    worker.reader._eof_event.set()
    monkeypatch.setattr(worker.reader, "sample_time_window", lambda **_: (
        np.repeat(frame[None], 8, axis=0), 0.0, 10.0, 10.0,
    ))
    worker._loop()

    status = worker.status()
    assert status.last_error is None
    assert status.roi_tracking_enabled is True
    assert status.persons_count == 2
    assert len(status.last_tracks) == 2
    assert status.inferences_count == 1
    assert status.alert_classes == ["fighting"]
    assert status.last_rois == []
    assert bus.recent_events() == []


def test_video_preprocessor_zoom_out_augmentation_preserves_shape_and_dtype() -> None:
    prep = PreprocessingConfig(num_frames=8, image_size=64, resize_short_side=72)
    aug = AugmentationConfig(
        enabled=True,
        random_horizontal_flip_prob=0.5,
        random_crop_scale_min=0.7,
        random_crop_scale_max=1.0,
        random_zoom_out_prob=1.0,
        random_zoom_out_scale_min=0.45,
        random_zoom_out_scale_max=0.70,
        color_jitter_enabled=False,
    )
    pre = VideoPreprocessor(preprocessing=prep, augmentation=aug, is_train=True)
    clip = np.zeros((8, 96, 128, 3), dtype=np.uint8)
    clip[:, 20:76, 30:98] = (200, 120, 60)
    tensor = pre(clip, rng=np.random.default_rng(7))
    assert tuple(tensor.shape) == (3, 8, 64, 64)
    assert tensor.dtype.is_floating_point


def test_warning_zone_with_roi_tracking_uses_roi_and_pose_for_midframe_fighting(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())
    cfg = AppConfig()
    cfg.detection.enabled = True
    cfg.service.snapshot_dir = str(tmp_path / "snaps_zone_roi")
    cfg.realtime.alert_classes = ["fighting"]
    cfg.realtime.confidence_threshold = 0.60

    class _ZonePlusRoiRunner(_NeutralRunner):
        def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
            n = int(batch_tensor.shape[0])
            return np.tile(np.array([[-1.0, 2.2]], dtype=np.float32), (n, 1))

    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_zone_roi",
            source=0,
            analysis_mode="behavior",
            warning_zone=(0.70, 0.65, 0.95, 0.95),
            roi_tracking_enabled=True,
            preserve_full_frame=False,
            smoothing_window=1,
            min_consecutive_detections=1,
            event_cooldown_sec=0.0,
            alert_classes=["fighting"],
        ),
        runner=_ZonePlusRoiRunner(),
        infer_lock=threading.Lock(),
        publisher=bus,
        config=cfg,
    )
    assert worker.roi_cropper is not None
    assert worker.pose_analyzer is not None

    frame = np.zeros((320, 480, 3), dtype=np.uint8)
    for idx in range(3):
        worker._track_frame(frame, timestamp_sec=idx * 0.20)

    clip = np.zeros((8, 320, 480, 3), dtype=np.uint8)
    probs, _, rois_meta, _ = worker._infer_clip(clip, clip_end=1.0)
    assert rois_meta and not rois_meta[0]["is_full_frame_fallback"]
    pose_scores, _, _, _, _ = worker._consume_pose_bundle()
    assert pose_scores["fighting"] >= 0.80
    pred_lbl, conf, _ = worker._fuse_predictions(probs, pose_scores)
    assert pred_lbl == "fighting"
    assert conf >= 0.80



def test_warning_zone_snapshot_zooms_around_intruder_and_zone(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())
    frame_w, frame_h = 260, 200
    frame = np.full((frame_h, frame_w, 3), 24, dtype=np.uint8)
    # Paint a bright green marker inside the warning zone around x in [170, 220], y in [80, 150].
    frame[80:150, 170:220] = (0, 220, 0)

    def make_worker(zoom: float, out_dir: Path) -> _CameraWorker:
        cfg = AppConfig()
        cfg.service.snapshot_dir = str(out_dir)
        cfg.realtime.warning_zone_snapshot_zoom = zoom
        return _CameraWorker(
            spec=CameraSpec(
                camera_id=f"cam_zoom_{zoom}",
                source=0,
                analysis_mode=WARNING_ZONE_MODE,
                warning_zone=(0.55, 0.30, 0.92, 0.85),
            ),
            runner=_NeutralRunner(),
            infer_lock=threading.Lock(),
            publisher=InMemoryEventBus(),
            config=cfg,
        )

    track = {"track_id": 7, "bbox_norm": [0.68, 0.36, 0.82, 0.78], "time_since_update": 0, "confidence": 0.93}
    unzoomed_dir = tmp_path / "unzoomed"
    zoomed_dir = tmp_path / "zoomed"
    w_10 = make_worker(1.0, unzoomed_dir)
    w_13 = make_worker(1.3, zoomed_dir)

    assert w_10._save_event_snapshot("snap10", frame, [], [track], alert_label=WARNING_ZONE_LABEL)
    assert w_13._save_event_snapshot("snap13", frame, [], [track], alert_label=WARNING_ZONE_LABEL)

    import cv2

    img_10 = cv2.imread(str(unzoomed_dir / "snap10.jpg"))
    img_13 = cv2.imread(str(zoomed_dir / "snap13.jpg"))
    assert img_10 is not None and img_13 is not None
    assert img_10.shape == (frame_h, frame_w, 3)
    assert img_13.shape == (frame_h, frame_w, 3)

    # Green pixels cover ~1.3^2 larger area in the zoomed snapshot while preserving the red zone box.
    green_10 = int(((img_10[:, :, 1] > 170) & (img_10[:, :, 0] < 60) & (img_10[:, :, 2] < 60)).sum())
    green_13 = int(((img_13[:, :, 1] > 170) & (img_13[:, :, 0] < 60) & (img_13[:, :, 2] < 60)).sum())
    assert green_13 > green_10 * 1.45

    crop = _CameraWorker._compute_snapshot_zoom_crop(
        frame_w, frame_h, 1.3, tracks_meta=[track], zone=(0.55, 0.30, 0.92, 0.85)
    )
    assert crop[2] - crop[0] == 200
    assert crop[3] - crop[1] == 154
    assert crop[0] <= int(track["bbox_norm"][0] * frame_w)
    assert crop[2] >= int(track["bbox_norm"][2] * frame_w)


def test_combined_worker_tracks_reuses_envelopes_and_fuses_pose_alert(monkeypatch, tmp_path) -> None:
    det = _CountingPoseDetector()
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: det)

    cfg = AppConfig()
    cfg.detection.enabled = True
    cfg.service.snapshot_dir = str(tmp_path / "snaps")
    cfg.realtime.alert_classes = ["fighting", "falling"]
    cfg.realtime.confidence_threshold = 0.80

    bus = InMemoryEventBus()
    spec = CameraSpec(
        camera_id="cam_combined",
        source=0,
        analysis_mode="behavior",
        roi_tracking_enabled=True,
        inference_interval_sec=0.8,
        smoothing_window=1,
        min_consecutive_detections=1,
        event_cooldown_sec=0.0,
        alert_classes=["fighting", "falling"],
    )
    worker = _CameraWorker(
        spec=spec,
        runner=_NeutralRunner(),
        infer_lock=threading.Lock(),
        publisher=bus,
        config=cfg,
    )

    frame = np.zeros((320, 480, 3), dtype=np.uint8)
    for idx in range(4):
        tracks_meta, _ = worker._track_frame(frame, timestamp_sec=idx * 0.20)

    assert len(tracks_meta) == 2
    assert "keypoints" in tracks_meta[0]
    assert len(tracks_meta[0]["keypoints"]) == 17
    calls_before_infer = det.calls
    assert calls_before_infer == 4
    assert worker._has_urgent_pose_alert() is True

    # _infer_clip MUST reuse _recent_tracks instead of running YOLO 8x/16x across frames
    clip = np.zeros((8, 320, 480, 3), dtype=np.uint8)
    probs, _, rois_meta, fallback_tracks = worker._infer_clip(clip)
    assert det.calls == calls_before_infer
    assert fallback_tracks == []
    assert len(rois_meta) >= 1
    assert not rois_meta[0]["is_full_frame_fallback"]

    pose_scores, peak_frame, peak_tracks, peak_label, _ = worker._consume_pose_bundle()
    assert pose_scores["fighting"] >= 0.80
    assert peak_label == "fighting"
    assert peak_frame is not None
    assert len(peak_tracks) == 2

    # Clip peak frame selector chooses the frame with active motion inside ROI instead of calm last frame
    action_clip = np.zeros((8, 120, 160, 3), dtype=np.uint8)
    action_clip[3, 20:80, 30:90, :] = 220
    selected = _CameraWorker._select_clip_action_frame(
        action_clip,
        [{"bbox_xyxy": [20, 10, 100, 90], "label": "shoplifting", "is_full_frame_fallback": False}],
        "shoplifting",
    )
    assert int(selected[40, 50, 0]) == 220

    pred_lbl, conf, prob_dict = worker._fuse_predictions(probs, pose_scores)
    assert pred_lbl == "fighting"
    assert conf >= 0.80
    assert "falling" in prob_dict

    evt = worker.event_detector.evaluate(
        predicted_label=pred_lbl,
        confidence=conf,
        probabilities=prob_dict,
        timestamp_sec=time.monotonic(),
        source=worker.safe_source,
    )
    assert evt is not None
    assert evt.label == "fighting"
    assert evt.event_id.startswith(f"evt_{worker.event_detector._run_id}_")
    assert worker._save_event_snapshot(
        evt.event_id,
        peak_frame,
        rois_meta,
        peak_tracks,
        alert_label=evt.label,
        alert_conf=evt.confidence,
    )

    assert worker.roi_cropper is not None
    envelopes = worker._collect_track_envelopes(worker._recent_tracks)
    reused_rois = worker.roi_cropper.build_rois_from_envelopes(clip, envelopes)
    assert len(reused_rois) >= 1


def test_combined_worker_emits_shoplifting_alert_on_3class_model(monkeypatch, tmp_path) -> None:
    class _ShopliftingRunner(BaseInferenceRunner):
        def __init__(self) -> None:
            super().__init__(
                class_mapping=ClassMapping.from_classes(["normal", "fighting", "shoplifting"]),
                preprocessor=VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64, clip_duration_sec=1.0)),
                architecture_name="r3d_18",
                device_label="cpu",
                temperature=1.0,
                recommended_threshold=0.70,
            )
            self.backend_name = "pytorch"

        def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
            n = int(batch_tensor.shape[0])
            return np.tile(np.array([[-1.0, -1.5, 2.2]], dtype=np.float32), (n, 1))

    det = _CountingPoseDetector()
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: det)

    cfg = AppConfig()
    cfg.detection.enabled = True
    cfg.service.snapshot_dir = str(tmp_path / "snaps")
    cfg.realtime.alert_classes = ["fighting", "falling", "shoplifting"]
    cfg.realtime.confidence_threshold = 0.80

    spec = CameraSpec(
        camera_id="cam_shop",
        source=0,
        analysis_mode="behavior",
        roi_tracking_enabled=True,
        smoothing_window=1,
        min_consecutive_detections=1,
        event_cooldown_sec=0.0,
        alert_classes=["fighting", "falling", "shoplifting"],
    )
    worker = _CameraWorker(
        spec=spec,
        runner=_ShopliftingRunner(),
        infer_lock=threading.Lock(),
        publisher=InMemoryEventBus(),
        config=cfg,
    )
    clip = np.zeros((8, 320, 480, 3), dtype=np.uint8)
    probs, _, rois_meta, _ = worker._infer_clip(clip)
    pred_lbl, conf, prob_dict = worker._fuse_predictions(probs, {"fighting": 0.0, "falling": 0.0})
    assert pred_lbl == "shoplifting"
    assert conf >= 0.80
    evt = worker.event_detector.evaluate(
        predicted_label=pred_lbl,
        confidence=conf,
        probabilities=prob_dict,
        timestamp_sec=time.monotonic(),
        source=worker.safe_source,
    )
    assert evt is not None
    assert evt.label == "shoplifting"
    assert len(rois_meta) >= 1


def test_fighting_requires_two_interacting_persons_in_pose_and_worker(monkeypatch, tmp_path) -> None:
    # 1) Pose analyzer must return 0.0 when 1 person shadow-boxes rapidly alone
    analyzer = PoseBehaviorAnalyzer()
    solo_scores: list[float] = []
    for step in range(4):
        trk = _trk(1, 400.0, 150.0, 820.0, 900.0, confidence=0.92)
        wx = 580.0 if step % 2 == 0 else 790.0
        kpts = _make_keypoints(
            l_shoulder=(520.0, 260.0, 0.9),
            r_shoulder=(610.0, 260.0, 0.9),
            r_wrist=(wx, 270.0, 0.95),
            l_hip=(530.0, 560.0, 0.9),
            r_hip=(600.0, 560.0, 0.9),
        )
        det = Detection(x1=400.0, y1=150.0, x2=820.0, y2=900.0, confidence=0.92, keypoints=kpts)
        solo_scores.append(analyzer.update(step * 0.15, [trk], [det])["fighting"])
    assert max(solo_scores) == 0.0

    # 2) Foreground shadow-boxer + smaller distant colleague (non-interacting depth) must NOT trigger fighting
    analyzer.reset()
    distant_pair_scores: list[float] = []
    for step in range(4):
        fg = _trk(1, 429.0, 159.0, 801.0, 909.0, confidence=0.90)
        bg = _trk(2, 822.0, 301.0, 953.0, 766.0, confidence=0.80)
        wx = 560.0 if step % 2 == 0 else 390.0  # punching away/left toward camera
        k_fg = _make_keypoints(
            l_shoulder=(540.0, 280.0, 0.9),
            r_shoulder=(630.0, 280.0, 0.9),
            l_wrist=(wx, 285.0, 0.95),
        )
        k_bg = _make_keypoints(l_shoulder=(860.0, 360.0, 0.9), r_shoulder=(910.0, 360.0, 0.9))
        d_fg = Detection(x1=429.0, y1=159.0, x2=801.0, y2=909.0, confidence=0.90, keypoints=k_fg)
        d_bg = Detection(x1=822.0, y1=301.0, x2=953.0, y2=766.0, confidence=0.80, keypoints=k_bg)
        distant_pair_scores.append(analyzer.update(step * 0.15, [fg, bg], [d_fg, d_bg])["fighting"])
    assert max(distant_pair_scores) == 0.0

    # 3) Worker with CNN always predicting fighting MUST suppress fighting when <2 interacting persons exist
    class _AlwaysFightRunner(BaseInferenceRunner):
        def __init__(self) -> None:
            super().__init__(
                class_mapping=ClassMapping.from_classes(["normal", "fighting", "shoplifting"]),
                preprocessor=VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64, clip_duration_sec=1.0)),
                architecture_name="r3d_18",
                device_label="cpu",
                temperature=1.0,
                recommended_threshold=0.80,
            )
            self.backend_name = "pytorch"

        def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
            n = int(batch_tensor.shape[0])
            return np.tile(np.array([[-1.0, 3.0, -2.0]], dtype=np.float32), (n, 1))

    class _SoloShadowBoxerDetector(BasePersonDetector):
        def __init__(self) -> None:
            self.step = 0

        def reset(self) -> None:
            self.step = 0

        def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
            self.step += 1
            wx = 470.0 if self.step % 2 == 0 else 650.0
            k_fg = _make_keypoints(
                l_shoulder=(500.0, 260.0, 0.9),
                r_shoulder=(600.0, 260.0, 0.9),
                r_wrist=(wx, 270.0, 0.95),
            )
            k_bg = _make_keypoints(l_shoulder=(860.0, 360.0, 0.9), r_shoulder=(910.0, 360.0, 0.9))
            return [
                Detection(x1=429.0, y1=159.0, x2=801.0, y2=909.0, confidence=0.90, keypoints=k_fg),
                Detection(x1=822.0, y1=301.0, x2=953.0, y2=766.0, confidence=0.78, keypoints=k_bg),
            ]

    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _SoloShadowBoxerDetector())
    cfg = AppConfig()
    cfg.detection.enabled = True
    cfg.service.snapshot_dir = str(tmp_path / "snaps")
    cfg.realtime.alert_classes = ["fighting", "falling", "shoplifting"]
    cfg.realtime.confidence_threshold = 0.80
    spec = CameraSpec(
        camera_id="cam_solo_test",
        source=0,
        analysis_mode="behavior",
        roi_tracking_enabled=True,
        smoothing_window=1,
        min_consecutive_detections=1,
        event_cooldown_sec=0.0,
        alert_classes=["fighting", "falling", "shoplifting"],
    )
    worker = _CameraWorker(
        spec=spec,
        runner=_AlwaysFightRunner(),
        infer_lock=threading.Lock(),
        publisher=InMemoryEventBus(),
        config=cfg,
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for i in range(4):
        worker._track_frame(frame, timestamp_sec=i * 0.15)
    assert worker._has_urgent_pose_alert() is False

    clip = np.zeros((8, 1080, 1920, 3), dtype=np.uint8)
    probs, _, rois_meta, _ = worker._infer_clip(clip)
    pose_scores, _, _, _, _ = worker._consume_pose_bundle()
    assert pose_scores["fighting"] == 0.0
    pred_lbl, _, prob_dict = worker._fuse_predictions(probs, pose_scores)
    assert pred_lbl != "fighting"
    assert prob_dict["fighting"] == 0.0
    assert all(r["label"] != "fighting" for r in rois_meta)
    assert worker.event_detector.evaluate(pred_lbl, 0.99, prob_dict, time.monotonic(), "cam") is None


def test_pose_analyzer_detects_reach_to_conceal_shoplifting_without_desk_false_positive() -> None:
    analyzer = PoseBehaviorAnalyzer()

    # Negative: calm desk worker typing with wrists in front of torso
    calm_scores: list[float] = []
    for step in range(5):
        t_calm = _trk(1, 500.0, 200.0, 680.0, 460.0)
        k_calm = _make_keypoints(
            l_shoulder=(540.0, 250.0, 0.95),
            r_shoulder=(630.0, 250.0, 0.95),
            l_hip=(545.0, 380.0, 0.9),
            r_hip=(625.0, 380.0, 0.9),
        )
        k_calm = tuple(
            (490.0, 310.0, 0.9) if idx == 7 else (
                460.0, 340.0, 0.9) if idx == 9 else (
                    580.0, 310.0, 0.9) if idx == 8 else (
                        505.0, 342.0, 0.9) if idx == 10 else pt
            for idx, pt in enumerate(k_calm)
        )
        det = Detection(x1=500.0, y1=200.0, x2=680.0, y2=460.0, confidence=0.92, keypoints=k_calm)
        calm_scores.append(analyzer.update(step * 0.25, [t_calm], [det])["shoplifting"])
    assert max(calm_scores) == 0.0

    # Positive: reach outward to shelf, then tuck item inside jacket chest across torso
    analyzer.reset()
    shop_scores: list[float] = []
    # Steps 0..1: lean & reach left toward shelf
    for step in range(2):
        t_reach = _trk(2, 440.0, 150.0, 890.0, 700.0)
        pts = [(0.0, 0.0, 0.0) for _ in range(17)]
        pts[5] = (680.0, 265.0, 0.98)
        pts[6] = (690.0, 270.0, 0.90)
        pts[7] = (605.0, 375.0, 0.98)
        pts[9] = (500.0 - step * 15.0, 415.0, 0.98)
        pts[11] = (810.0, 470.0, 0.98)
        pts[12] = (805.0, 475.0, 0.95)
        det = Detection(x1=440.0, y1=150.0, x2=890.0, y2=700.0, confidence=0.92, keypoints=tuple(pts))
        shop_scores.append(analyzer.update(step * 0.25, [t_reach], [det])["shoplifting"])

    # Steps 2..3: retract hand inside jacket chest opening with elbow winged out
    for step in range(2, 4):
        t_conceal = _trk(2, 580.0, 60.0, 880.0, 700.0)
        pts = [(0.0, 0.0, 0.0) for _ in range(17)]
        pts[5] = (815.0, 250.0, 0.99)
        pts[6] = (680.0, 255.0, 0.99)
        pts[7] = (810.0, 355.0, 0.95)
        pts[9] = (710.0 - (step - 2) * 15.0, 340.0, 0.97)
        pts[8] = (635.0, 355.0, 0.98)
        pts[10] = (630.0, 390.0, 0.98)
        pts[11] = (815.0, 490.0, 0.99)
        pts[12] = (710.0, 490.0, 0.99)
        det = Detection(x1=580.0, y1=60.0, x2=880.0, y2=700.0, confidence=0.93, keypoints=tuple(pts))
        shop_scores.append(analyzer.update(step * 0.25, [t_conceal], [det])["shoplifting"])

    assert max(shop_scores) >= 0.80

    # Negative: standing and reaching/browsing WITHOUT concealing or fleeing MUST stay 0.0
    analyzer.reset()
    reach_only_scores: list[float] = []
    for step in range(5):
        t_reach = _trk(3, 440.0, 150.0, 890.0, 700.0)
        pts = [(0.0, 0.0, 0.0) for _ in range(17)]
        pts[5] = (680.0, 265.0, 0.98)
        pts[6] = (690.0, 270.0, 0.90)
        pts[7] = (605.0, 375.0, 0.98)
        pts[9] = (500.0, 415.0, 0.98)
        pts[11] = (810.0, 470.0, 0.98)
        pts[12] = (805.0, 475.0, 0.95)
        det = Detection(x1=440.0, y1=150.0, x2=890.0, y2=700.0, confidence=0.92, keypoints=tuple(pts))
        reach_only_scores.append(analyzer.update(step * 0.25, [t_reach], [det])["shoplifting"])
    assert max(reach_only_scores) == 0.0

    # Positive: reach to shelf, retract, then run rapidly away across scene (snatch and flee)
    analyzer.reset()
    flee_scores: list[float] = []
    for step in range(2):
        t_reach = _trk(4, 440.0, 150.0, 890.0, 700.0)
        pts = [(0.0, 0.0, 0.0) for _ in range(17)]
        pts[5] = (680.0, 265.0, 0.98)
        pts[6] = (690.0, 270.0, 0.90)
        pts[7] = (605.0, 375.0, 0.98)
        pts[9] = (490.0, 415.0, 0.98)
        pts[11] = (810.0, 470.0, 0.98)
        pts[12] = (805.0, 475.0, 0.95)
        det = Detection(x1=440.0, y1=150.0, x2=890.0, y2=700.0, confidence=0.92, keypoints=tuple(pts))
        flee_scores.append(analyzer.update(step * 0.25, [t_reach], [det])["shoplifting"])

    for step in range(2, 5):
        shift_x = (step - 1) * 160.0
        t_flee = _trk(4, 520.0 + shift_x, 150.0, 760.0 + shift_x, 700.0)
        pts = [(0.0, 0.0, 0.0) for _ in range(17)]
        pts[5] = (620.0 + shift_x, 265.0, 0.98)
        pts[6] = (670.0 + shift_x, 265.0, 0.95)
        pts[9] = (640.0 + shift_x, 420.0, 0.95)
        pts[11] = (625.0 + shift_x, 470.0, 0.98)
        pts[12] = (665.0 + shift_x, 470.0, 0.98)
        det = Detection(
            x1=520.0 + shift_x,
            y1=150.0,
            x2=760.0 + shift_x,
            y2=700.0,
            confidence=0.92,
            keypoints=tuple(pts),
        )
        flee_scores.append(analyzer.update(step * 0.25, [t_flee], [det])["shoplifting"])
    assert max(flee_scores) >= 0.80


def test_shoplifting_zone_requires_the_same_visible_wrist_to_reach_and_tuck() -> None:
    zone = (25.0, 140.0, 60.0, 180.0)
    analyzer = PoseBehaviorAnalyzer()
    person = _trk(1, 25, 75, 190, 280)

    def observe(ts: float, left: tuple[float, float, float], right: tuple[float, float, float], shift: float = 0) -> None:
        points = list(_make_keypoints(
            l_shoulder=(100.0, 100.0, 0.99), r_shoulder=(160.0, 100.0, 0.99),
            l_hip=(108.0, 210.0, 0.99), r_hip=(155.0, 210.0, 0.99),
            l_wrist=left, r_wrist=right,
        ))
        points[7] = (85.0, 145.0, 0.99)
        points[8] = (179.0, 148.0, 0.99)
        points = [(x + shift, y, confidence) if confidence else (x, y, confidence) for x, y, confidence in points]
        det = Detection(25, 75, 190, 280, 0.99, keypoints=tuple(points))
        analyzer.update(ts, [person], [det], shoplifting_zone=zone, require_shoplifting_zone=True)

    hand_down = (103.0, 158.0, 0.99)
    hand_hidden = (0.0, 0.0, 0.0)
    right_idle = (170.0, 210.0, 0.99)
    reach = (40.0, 160.0, 0.99)
    tuck = (128.0, 150.0, 0.99)

    observe(1.0, hand_down, right_idle)
    observe(1.2, tuck, right_idle)
    assert analyzer.shoplifting_evidence(1.2) == {}
    observe(1.4, reach, right_idle)
    observe(1.6, hand_down, tuck)
    assert analyzer.shoplifting_evidence(1.6) == {}
    observe(1.8, reach, right_idle)
    observe(2.0, hand_hidden, right_idle)
    observe(2.2, tuck, right_idle)
    assert analyzer.shoplifting_evidence(2.2) == {}
    observe(2.4, reach, right_idle)
    observe(2.6, tuck, right_idle)
    assert analyzer.shoplifting_evidence(2.6) == {}
    observe(2.8, reach, right_idle)  # Returning the wrist to the zone cancels the first tuck.
    assert analyzer.shoplifting_evidence(2.8) == {}
    observe(3.0, tuck, right_idle)
    observe(3.2, tuck, right_idle)
    assert analyzer.shoplifting_evidence(3.2) == {1: 2.8}
    assert analyzer.shoplifting_evidence(5.3) == {}
    analyzer.update(3.4, [], [], shoplifting_zone=zone, require_shoplifting_zone=True)
    assert analyzer.shoplifting_evidence(3.4) == {1: 2.8}
    analyzer.reset()

    observe(4.0, hand_down, right_idle)
    observe(4.2, hand_down, right_idle, shift=-60.0)
    observe(4.4, tuck, right_idle, shift=-60.0)
    observe(4.6, tuck, right_idle, shift=-60.0)
    assert analyzer.shoplifting_evidence(4.6) == {}  # Body translation alone is not a reach.

    analyzer.reset()
    zone = (25.0, 120.0, 180.0, 200.0)
    observe(5.0, hand_down, right_idle)
    observe(5.2, reach, right_idle)
    observe(5.4, tuck, right_idle)
    assert analyzer.shoplifting_evidence(5.4) == {}
    observe(5.6, tuck, right_idle)
    assert analyzer.shoplifting_evidence(5.6) == {1: 5.2}


def test_tracking_backfill_returns_bounded_fresh_frames_in_capture_order() -> None:
    reader = ThreadedStreamReader(source=0, max_buffer_frames=32)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    for index in range(21):
        reader._buffer.append(FramePacket(index / 10, frame, index))

    options = {"sample_interval_sec": 0.21, "max_age_sec": 0.95, "max_samples": 4}
    assert [p.frame_index for p in reader.get_recent_tracking_frames(5, **options)] == [11, 14, 17, 20]
    assert [p.frame_index for p in reader.get_recent_tracking_frames(15, **options)] == [17, 20]
    assert [p.frame_index for p in reader.get_recent_tracking_frames(-1, **options)] == [20]
    assert reader.get_recent_tracking_frames(20, **options) == []
    assert [p.frame_index for p in reader.get_recent_tracking_frames(
        0, sample_interval_sec=0.21, max_age_sec=2.0, max_samples=3,
    )] == [2, 11, 20]
    sampled = reader.sample_time_window(0.5, 4, end_frame_index=15)
    assert sampled is not None
    assert sampled[2:] == (1.0, 1.5)


def test_fighting_pose_cannot_override_low_model_score_on_cpu_profile() -> None:
    from core.config import load_config

    worker = _CameraWorker(
        spec=CameraSpec(camera_id="test-fighting-guard", source=0),
        runner=_NeutralRunner(),
        infer_lock=threading.Lock(),
        publisher=InMemoryEventBus(),
        config=load_config("configs/phase2_cpu.yaml"),
    )
    label, _, scores = worker._fuse_predictions(np.array([0.99, 0.01]), {"fighting": 0.86})
    assert label == "normal"
    assert scores["fighting"] == 0.01
    worker.smoother.reset()
    label, confidence, _ = worker._fuse_predictions(np.array([0.30, 0.70]), {"fighting": 0.86})
    assert label == "fighting"
    assert confidence == 0.86


def test_shoplifting_worker_confirms_two_fresh_clips_for_one_track(monkeypatch) -> None:
    class _ShopliftingRunner(_NeutralRunner):
        def __init__(self) -> None:
            super().__init__()
            self.class_mapping = ClassMapping.from_classes(["normal", "fighting", "shoplifting"])

        def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
            return np.tile(np.array([[0.0, 0.0, 6.0]], dtype=np.float32), (len(batch_tensor), 1))

    class _NoPersonDetector(_CountingPoseDetector):
        def detect(self, image_rgb: np.ndarray) -> list[Detection]:
            return []

    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _NoPersonDetector())
    cfg = AppConfig()
    worker = _CameraWorker(
        spec=CameraSpec(camera_id="test-zone", source=0, shoplifting_zone=(0.1, 0.1, 0.3, 0.3),
                        confidence_threshold=0.80, alert_classes=["shoplifting"], require_shoplifting_zone=True),
        runner=_ShopliftingRunner(), infer_lock=threading.Lock(), publisher=InMemoryEventBus(), config=cfg,
    )
    assert worker.pose_analyzer is not None
    evidence: dict[int, float] = {}
    monkeypatch.setattr(worker.pose_analyzer, "shoplifting_evidence", lambda ts: evidence.copy())
    clip = np.zeros((8, 120, 160, 3), dtype=np.uint8)

    evidence[1] = 1.0
    # A full-frame fallback cannot contribute even with a strongly positive model.
    probs, _, _, _ = worker._infer_clip(clip, 1.2)
    assert worker._fuse_predictions(probs, {"shoplifting": 0.99})[0] != "shoplifting"
    assert worker._confirm_shoplifting(1.2, 1.2) is None

    worker._recent_tracks.clear()
    worker._recent_tracks.append([_trk(1, 25, 20, 85, 115)])
    worker._infer_clip(clip, 1.4)
    assert worker._confirm_shoplifting(1.4, 1.4) is None
    assert worker._confirm_shoplifting(1.4, 1.5) is None

    evidence.clear()
    evidence[2] = 1.5
    worker._recent_tracks.clear()
    worker._recent_tracks.append([_trk(2, 25, 20, 85, 115)])
    worker._infer_clip(clip, 1.6)
    assert worker._confirm_shoplifting(1.6, 1.6) is None
    worker._infer_clip(clip, 1.8)
    suspect = worker._confirm_shoplifting(1.8, 1.8)
    assert suspect is not None and suspect.track_id == 2 and suspect.consecutive_count == 2


def test_clinch_merge_preserves_fighting_shortly_after_interacting_pair(monkeypatch, tmp_path) -> None:
    class _FightPhaseDetector(BasePersonDetector):
        def __init__(self) -> None:
            self.merged = False

        def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
            if not self.merged:
                return [
                    Detection(x1=200.0, y1=120.0, x2=290.0, y2=320.0, confidence=0.92),
                    Detection(x1=260.0, y1=125.0, x2=350.0, y2=325.0, confidence=0.90),
                ]
            return [Detection(x1=210.0, y1=130.0, x2=340.0, y2=325.0, confidence=0.91)]

    class _FightRunner(_NeutralRunner):
        def __init__(self) -> None:
            super().__init__()
            self.class_mapping = ClassMapping.from_classes(["normal", "fighting", "shoplifting"])

        def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
            return np.tile(np.array([[-1.0, 3.5, -2.0]], dtype=np.float32), (len(batch_tensor), 1))

    det = _FightPhaseDetector()
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: det)
    cfg = AppConfig()
    cfg.detection.enabled = True
    cfg.service.snapshot_dir = str(tmp_path / "snaps_clinch")
    cfg.realtime.alert_classes = ["fighting"]
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_clinch",
            source=0,
            analysis_mode="behavior",
            roi_tracking_enabled=True,
            smoothing_window=1,
            min_consecutive_detections=1,
            confidence_threshold=0.62,
            alert_classes=["fighting"],
        ),
        runner=_FightRunner(),
        infer_lock=threading.Lock(),
        publisher=InMemoryEventBus(),
        config=cfg,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(2):
        worker._track_frame(frame, timestamp_sec=10.0 + i * 0.2)

    det.merged = True
    worker._recent_tracks.clear()
    for i in range(2):
        worker._track_frame(frame, timestamp_sec=11.0 + i * 0.2)

    clip = np.zeros((8, 480, 640, 3), dtype=np.uint8)
    probs, _, rois_meta, _ = worker._infer_clip(clip, clip_end=11.4)
    assert rois_meta and rois_meta[0]["label"] == "fighting"
    assert probs[1] > 0.80
    pred_lbl, conf, _ = worker._fuse_predictions(probs, {"fighting": 0.0})
    assert pred_lbl == "fighting"
    assert conf > 0.80


def test_disabled_shoplifting_folds_into_normal_for_fighting_only(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())
    cfg = AppConfig()
    cfg.detection.enabled = True
    cfg.service.snapshot_dir = str(tmp_path / "snaps_fight_only")
    cfg.realtime.alert_classes = ["fighting"]
    cfg.realtime.fighting_pose_min_model_score = 0.35

    class _ThreeClassFightShopRunner(_NeutralRunner):
        def __init__(self) -> None:
            super().__init__()
            self.class_mapping = ClassMapping.from_classes(["normal", "fighting", "shoplifting"])

        def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
            return np.tile(np.array([[-0.5, 0.6, 0.8]], dtype=np.float32), (len(batch_tensor), 1))

    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_fight_only",
            source=0,
            analysis_mode="behavior",
            roi_tracking_enabled=True,
            smoothing_window=1,
            min_consecutive_detections=1,
            confidence_threshold=0.55,
            alert_classes=["fighting"],
            require_shoplifting_zone=False,
        ),
        runner=_ThreeClassFightShopRunner(),
        infer_lock=threading.Lock(),
        publisher=InMemoryEventBus(),
        config=cfg,
    )
    clip = np.zeros((8, 320, 480, 3), dtype=np.uint8)
    probs, _, rois_meta, _ = worker._infer_clip(clip, clip_end=1.0)
    assert probs[2] == 0.0
    assert abs(float(np.sum(probs)) - 1.0) < 1e-6
    assert rois_meta and rois_meta[0]["label"] != "shoplifting"
    pred_lbl, conf, prob_dict = worker._fuse_predictions(probs, {"fighting": 0.90, "shoplifting": 0.99})
    assert pred_lbl == "fighting"
    assert conf == pytest.approx(0.90)
    assert prob_dict["shoplifting"] == 0.0


def test_warning_zone_no_spam_on_stationary_occlusion_and_reid_while_alerting_new_person(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())
    config = AppConfig()
    config.realtime.warning_zone_presence_sec = 0.3
    config.realtime.warning_zone_rearm_sec = 4.0
    config.realtime.warning_zone_occlusion_grace_sec = 30.0
    config.service.snapshot_dir = str(tmp_path)
    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_zone_dedup",
            source=0,
            analysis_mode=WARNING_ZONE_MODE,
            warning_zone=(0.15, 0.25, 0.70, 0.85),
        ),
        runner=_NeutralRunner(),
        infer_lock=threading.Lock(),
        publisher=bus,
        config=config,
    )
    frame = np.zeros((160, 200, 3), dtype=np.uint8)
    person_a_id1 = {"track_id": 1, "bbox_norm": [0.22, 0.20, 0.34, 0.65], "time_since_update": 0, "confidence": 0.88}
    person_a_wobble = {"track_id": 1, "bbox_norm": [0.145, 0.20, 0.149, 0.65], "time_since_update": 0, "confidence": 0.85}
    person_a_reid7 = {"track_id": 7, "bbox_norm": [0.23, 0.21, 0.35, 0.66], "time_since_update": 0, "confidence": 0.86}
    person_b_new2 = {"track_id": 2, "bbox_norm": [0.48, 0.22, 0.60, 0.70], "time_since_update": 0, "confidence": 0.91}

    assert worker._update_warning_zone(frame, [person_a_id1], 1.0, "2026-12-03T06:00:00Z") is None
    assert worker._update_warning_zone(frame, [person_a_id1], 1.5, "2026-12-03T06:00:00Z") == 0.88
    assert len(bus.recent_events()) == 1

    # Staying inside, flickering out for 8s (occluded), boundary wobble, and getting new track_id #7 must NOT spam.
    assert worker._update_warning_zone(frame, [], 5.0, "2026-12-03T06:00:05Z") is None
    assert worker._update_warning_zone(frame, [person_a_wobble], 9.0, "2026-12-03T06:00:09Z") is None
    assert worker._update_warning_zone(frame, [person_a_reid7], 11.0, "2026-12-03T06:00:11Z") == 0.86
    assert len(bus.recent_events()) == 1

    # A second distinct person walking into the zone triggers 1 new alert showing only that new person.
    assert worker._update_warning_zone(frame, [person_a_reid7, person_b_new2], 12.0, "2026-12-03T06:00:12Z") == 0.86
    assert worker._update_warning_zone(frame, [person_a_reid7, person_b_new2], 12.5, "2026-12-03T06:00:12Z") == 0.91
    events = bus.recent_events()
    assert len(events) == 2
    assert events[0]["track_id"] == 1
    assert [t["track_id"] for t in events[0]["tracks"]] == [1]
    newest = events[-1]
    assert newest["track_id"] == 2
    assert [t["track_id"] for t in newest["tracks"]] == [2]


def test_warning_zone_alerts_new_entrant_on_first_frame_even_at_occupant_spot(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())
    config = AppConfig()
    config.realtime.warning_zone_presence_sec = 0.0
    config.realtime.warning_zone_rearm_sec = 2.0
    config.realtime.warning_zone_occlusion_grace_sec = 30.0
    config.service.snapshot_dir = str(tmp_path)
    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_zone_new_entrant",
            source=0,
            analysis_mode=WARNING_ZONE_MODE,
            warning_zone=(0.15, 0.25, 0.70, 0.85),
        ),
        runner=_NeutralRunner(),
        infer_lock=threading.Lock(),
        publisher=bus,
        config=config,
    )
    frame = np.zeros((160, 200, 3), dtype=np.uint8)
    seated_a = {"track_id": 1, "bbox_norm": [0.30, 0.30, 0.42, 0.70], "time_since_update": 0, "confidence": 0.80}

    # Person A alerts on the very first frame inside.
    assert worker._update_warning_zone(frame, [seated_a], 1.0, "t1") == 0.80
    assert len(bus.recent_events()) == 1

    # A is hidden behind a monitor; person B is first seen outside, then walks onto A's exact spot.
    b_outside = {"track_id": 5, "bbox_norm": [0.80, 0.30, 0.92, 0.70], "time_since_update": 0, "confidence": 0.90}
    b_on_a_spot = {"track_id": 5, "bbox_norm": [0.30, 0.30, 0.42, 0.70], "time_since_update": 0, "confidence": 0.90}
    worker._update_warning_zone(frame, [b_outside], 3.0, "t3")
    assert worker._update_warning_zone(frame, [b_on_a_spot], 4.0, "t4") == 0.90
    events = bus.recent_events()
    assert len(events) == 2
    assert events[-1]["track_id"] == 5
    assert [t["track_id"] for t in events[-1]["tracks"]] == [5]

    # Person C walks in from outside right next to A while A is still visible: alerted at once, only C in payload.
    c_outside = {"track_id": 6, "bbox_norm": [0.02, 0.30, 0.10, 0.70], "time_since_update": 0, "confidence": 0.85}
    c_inside = {"track_id": 6, "bbox_norm": [0.36, 0.31, 0.48, 0.71], "time_since_update": 0, "confidence": 0.85}
    worker._update_warning_zone(frame, [seated_a, b_on_a_spot, c_outside], 5.0, "t5")
    worker._update_warning_zone(frame, [seated_a, b_on_a_spot, c_inside], 6.0, "t6")
    events = bus.recent_events()
    assert len(events) == 3
    assert [t["track_id"] for t in events[-1]["tracks"]] == [6]

    # Everybody staying inside for a long time does not spam.
    for ts in range(7, 40):
        worker._update_warning_zone(frame, [seated_a, b_on_a_spot, c_inside], float(ts), f"t{ts}")
    assert len(bus.recent_events()) == 3


def test_warning_zone_rejects_chair_and_low_pose_while_alerting_verified_person(monkeypatch, tmp_path) -> None:
    from tracking.detector import BasePersonVerifier, is_plausible_pose_person

    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())

    chair_kpts = [[0.25, 0.30, c] for c in [0.08, 0.04, 0.04, 0.40, 0.49] + [0.94, 0.94, 0.8, 0.8, 0.6, 0.6, 0.8, 0.8, 0.4, 0.4, 0.3, 0.3]]
    human_kpts = [[0.45, 0.30, c] for c in [0.85, 0.80, 0.80, 0.70, 0.75] + [0.95] * 12]
    assert not is_plausible_pose_person(0.28, 1, 0.32, chair_kpts)
    assert is_plausible_pose_person(0.28, 1, 0.38, human_kpts)

    class _StubVerifier(BasePersonVerifier):
        def __init__(self) -> None:
            self.calls = 0

        def verify_person(self, frame_rgb, bbox_norm, *, min_person_conf=None) -> bool:
            self.calls += 1
            # Reject objects on the left half (chair region), accept real people on the right half.
            return bbox_norm[0] >= 0.40

    verifier = _StubVerifier()
    config = AppConfig()
    config.realtime.warning_zone_presence_sec = 0.0
    config.realtime.warning_zone_min_conf = 0.35
    config.service.snapshot_dir = str(tmp_path)
    bus = InMemoryEventBus()
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_chair_filter",
            source=0,
            analysis_mode=WARNING_ZONE_MODE,
            warning_zone=(0.15, 0.25, 0.80, 0.85),
        ),
        runner=_NeutralRunner(),
        infer_lock=threading.Lock(),
        publisher=bus,
        config=config,
        person_verifier=verifier,
    )
    frame = np.zeros((160, 200, 3), dtype=np.uint8)
    chair_low = {"track_id": 8, "bbox_norm": [0.20, 0.28, 0.29, 0.50], "time_since_update": 0, "confidence": 0.32, "keypoints": chair_kpts}
    chair_high = {"track_id": 9, "bbox_norm": [0.20, 0.28, 0.29, 0.50], "time_since_update": 0, "confidence": 0.65, "keypoints": human_kpts}
    real_person = {"track_id": 10, "bbox_norm": [0.45, 0.28, 0.55, 0.70], "time_since_update": 0, "confidence": 0.78, "keypoints": human_kpts}

    # Chair #8 (low conf + no head keypoints) rejected before verifier even runs.
    assert worker._update_warning_zone(frame, [chair_low], 1.0, "t1") is None
    assert verifier.calls == 0
    assert len(bus.recent_events()) == 0

    # Chair #9 (high conf hallucination) rejected by multi-class verifier, cached for <1.0s.
    assert worker._update_warning_zone(frame, [chair_high], 2.0, "t2") is None
    assert worker._update_warning_zone(frame, [chair_high], 2.4, "t2.4") is None
    assert verifier.calls == 1
    assert len(bus.recent_events()) == 0

    # Real person #10 entering on first frame is verified and alerted immediately with only [10].
    assert worker._update_warning_zone(frame, [chair_high, real_person], 2.8, "t2.8") == 0.78
    events = bus.recent_events()
    assert len(events) == 1
    assert events[0]["track_id"] == 10
    assert [t["track_id"] for t in events[0]["tracks"]] == [10]


def test_fighting_precision_suppresses_uncorroborated_walking_while_preserving_real_fights(monkeypatch) -> None:
    monkeypatch.setattr("services.camera_manager.build_person_detector", lambda cfg: _CountingPoseDetector())

    class _ThreeClassRunner(_NeutralRunner):
        def __init__(self) -> None:
            super().__init__()
            self.class_mapping = ClassMapping.from_classes(["normal", "fighting", "shoplifting"])

    cfg = AppConfig()
    cfg.realtime.confidence_threshold = 0.55
    cfg.realtime.smoothing_window = 1
    cfg.realtime.fighting_pose_min_model_score = 0.35
    cfg.realtime.fighting_uncorroborated_min_model_score = 0.88
    worker = _CameraWorker(
        spec=CameraSpec(
            camera_id="cam_fight_precision",
            source=0,
            analysis_mode="behavior",
            roi_tracking_enabled=True,
            detector_backend="yolo",
            confidence_threshold=0.55,
            smoothing_window=1,
            alert_classes=["fighting"],
            require_shoplifting_zone=True,
        ),
        runner=_ThreeClassRunner(),
        infer_lock=threading.Lock(),
        publisher=InMemoryEventBus(),
        config=cfg,
    )
    worker._last_clip_allows_fighting = True

    # Two people walking past each other: moderate CNN score (0.82), zero pose kinematics -> suppressed.
    lbl, _, probs = worker._fuse_predictions(np.array([0.18, 0.82, 0.0]), {"fighting": 0.0})
    assert lbl == "normal"
    assert probs["fighting"] == 0.0

    # Real struggle corroborated by pose (model 0.67 + pose 0.58) -> fighting preserved.
    lbl, conf, _ = worker._fuse_predictions(np.array([0.33, 0.67, 0.0]), {"fighting": 0.58})
    assert lbl == "fighting"
    assert conf >= 0.67

    # High-certainty fight clinch even if pose missed hands (model 0.95 + pose 0.0) -> fighting preserved.
    lbl, conf, _ = worker._fuse_predictions(np.array([0.05, 0.95, 0.0]), {"fighting": 0.0})
    assert lbl == "fighting"
    assert conf >= 0.95


def test_pose_detects_close_grappling_clinch_and_event_detector_fast_confirms(monkeypatch) -> None:
    from inference.postprocess import EventDetector
    from tracking.bytetrack import TrackedPerson
    from tracking.detector import Detection
    from tracking.pose_behavior import PoseBehaviorAnalyzer

    analyzer = PoseBehaviorAnalyzer()

    def _kpts(cx: float, cy: float, wrist_x: float, wrist_y: float) -> tuple[tuple[float, float, float], ...]:
        pts = [(cx, cy, 0.9)] * 17
        pts[0] = (cx, cy - 60.0, 0.95)
        pts[5] = (cx - 20.0, cy - 30.0, 0.95)
        pts[6] = (cx + 20.0, cy - 30.0, 0.95)
        pts[9] = (wrist_x, wrist_y, 0.95)
        pts[10] = (wrist_x, wrist_y, 0.95)
        return tuple(pts)

    # Two people overlapping closely (clinch/grappling) with hands on opponent torso and moderate shove motion.
    t1_a = TrackedPerson(track_id=1, x1=100, y1=100, x2=180, y2=260, confidence=0.85, vx=30.0, vy=0.0, hits=2, time_since_update=0)
    t2_a = TrackedPerson(track_id=2, x1=150, y1=100, x2=230, y2=260, confidence=0.85, vx=-30.0, vy=0.0, hits=2, time_since_update=0)
    d1_a = Detection(x1=100, y1=100, x2=180, y2=260, confidence=0.85, keypoints=_kpts(140, 180, 170, 145))
    d2_a = Detection(x1=150, y1=100, x2=230, y2=260, confidence=0.85, keypoints=_kpts(190, 180, 155, 145))
    analyzer.update(0.0, [t1_a, t2_a], [d1_a, d2_a])

    t1_b = TrackedPerson(track_id=1, x1=108, y1=100, x2=188, y2=260, confidence=0.85, vx=35.0, vy=0.0, hits=3, time_since_update=0)
    t2_b = TrackedPerson(track_id=2, x1=145, y1=100, x2=225, y2=260, confidence=0.85, vx=-35.0, vy=0.0, hits=3, time_since_update=0)
    d1_b = Detection(x1=108, y1=100, x2=188, y2=260, confidence=0.85, keypoints=_kpts(148, 180, 182, 145))
    d2_b = Detection(x1=145, y1=100, x2=225, y2=260, confidence=0.85, keypoints=_kpts(185, 180, 148, 145))
    s1 = analyzer.update(0.5, [t1_b, t2_b], [d1_b, d2_b])
    assert s1["fighting"] >= 0.55

    # Even with a 1.5s CPU gap (<= 2.0s), streak still accumulates to >= 0.83.
    s2 = analyzer.update(2.0, [t1_b, t2_b], [d1_b, d2_b])
    assert s2["fighting"] >= 0.83

    # EventDetector fast_confirm fires on window 1 when corroborated, but still enforces cooldown.
    det = EventDetector(alert_classes=["fighting"], min_consecutive_detections=2, cooldown_sec=6.0)
    assert det.evaluate("fighting", 0.60, {"fighting": 0.60}, 1.0, "cam", fast_confirm=False) is None
    det.reset()
    evt = det.evaluate("fighting", 0.90, {"fighting": 0.90}, 1.0, "cam", fast_confirm=True)
    assert evt is not None and evt.label == "fighting"
    assert det.evaluate("fighting", 0.92, {"fighting": 0.92}, 3.0, "cam", fast_confirm=True) is None





