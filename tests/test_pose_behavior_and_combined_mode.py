"""Tests for PoseBehaviorAnalyzer and combined tracking + behavior worker mode."""

from __future__ import annotations

import threading
import time
from typing import Sequence

import numpy as np

from core.config import AppConfig, PreprocessingConfig
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from inference.accelerators import BaseInferenceRunner
from inference.stream_reader import FramePacket, ThreadedStreamReader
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
