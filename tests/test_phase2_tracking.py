"""Phase 2 tests for Person Detection, ByteTrack two-stage association, and Interaction ROI cropping."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.config import DetectionTrackingConfig, PreprocessingConfig
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from inference.predictor import VideoPredictor
from models.checkpoint import save_checkpoint
from models.factory import ModelFactory
from tracking.bytetrack import ByteTracker
from tracking.detector import BasePersonDetector, Detection
from tracking.roi import InteractionROICropper
from utils.synthetic import create_synthetic_video


class _StubMultiPersonDetector(BasePersonDetector):
    """Deterministic stub yielding 2 interacting persons (left) + 1 distant person (right)."""

    def __init__(self) -> None:
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
        dx = self._step * 2.0
        self._step += 1
        return [
            Detection(x1=20 + dx, y1=30, x2=70 + dx, y2=110, confidence=0.88),
            Detection(x1=62 + dx, y1=32, x2=112 + dx, y2=112, confidence=0.84),
            Detection(x1=240, y1=40, x2=285, y2=115, confidence=0.91),
        ]


def test_bytetrack_two_stage_association_recovers_occluded_person() -> None:
    tracker = ByteTracker(high_thresh=0.50, low_thresh=0.10, match_iou=0.30, max_age=10)

    # Frame 1 & 2: Two clear high-confidence persons
    t1 = tracker.update([
        Detection(10, 10, 60, 110, confidence=0.90),
        Detection(200, 20, 250, 120, confidence=0.85),
    ])
    assert len(t1) == 2
    ids_initial = {t.track_id for t in t1}

    t2 = tracker.update([
        Detection(14, 10, 64, 110, confidence=0.88),
        Detection(204, 20, 254, 120, confidence=0.86),
    ])
    assert {t.track_id for t in t2} == ids_initial

    # Frame 3: Person 1 is heavily occluded (low confidence 0.22 < high_thresh=0.50) -> Stage 2 ByteTrack MUST recover!
    t3 = tracker.update([
        Detection(18, 10, 68, 110, confidence=0.22),
        Detection(208, 20, 258, 120, confidence=0.87),
    ])
    assert len(t3) == 2
    assert {t.track_id for t in t3} == ids_initial


def test_interaction_roi_clusterer_groups_interacting_persons() -> None:
    cfg = DetectionTrackingConfig(
        enabled=True,
        interaction_expand_ratio=0.20,
        interaction_distance_ratio=0.50,
        max_rois_per_window=4,
        min_roi_size=32,
    )
    cropper = InteractionROICropper(config=cfg, detector=_StubMultiPersonDetector())
    dummy_clip = np.zeros((8, 160, 320, 3), dtype=np.uint8)

    rois, per_frame_tracks = cropper.extract_clip_rois(dummy_clip, reset_tracker=True)
    assert len(per_frame_tracks) == 8
    # Expect 2 ROIs: Cluster 0 (2 interacting persons on the left) prioritized ahead of Cluster 1 (1 distant person)
    assert len(rois) == 2
    assert rois[0].num_persons == 2
    assert rois[0].is_full_frame_fallback is False
    assert rois[0].clip_rgb.shape[0] == 8
    assert rois[1].num_persons == 1

    # Depth-mismatched foreground person vs distant smaller person must NOT cluster together
    fg_vs_bg = {
        1: [429.0, 159.0, 801.0, 909.0],
        2: [822.0, 301.0, 953.0, 766.0],
    }
    depth_clip = np.zeros((4, 1080, 1920, 3), dtype=np.uint8)
    depth_rois = cropper.build_rois_from_envelopes(depth_clip, fg_vs_bg)
    assert all(r.num_persons == 1 for r in depth_rois)


def test_video_predictor_with_roi_tracking_end_to_end(tmp_path: Path) -> None:
    model = ModelFactory.create("r3d_18", num_classes=2, pretrained=False)
    prep = VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64, resize_short_side=72))
    ckpt = save_checkpoint(
        path=tmp_path / "roi_test.pth",
        model=model,
        class_mapping=ClassMapping.from_classes(["normal", "fighting"]),
        preprocessing_metadata=prep.to_metadata(),
        config_dict={},
        epoch=1,
        best_metric=0.5,
    )
    sample = create_synthetic_video(tmp_path / "wide_scene.mp4", num_frames=24, fps=12.0, width=240, height=160, pattern="fighting")

    det_cfg = DetectionTrackingConfig(enabled=True, detector_backend="motion_fallback", min_roi_size=32)
    predictor = VideoPredictor(
        checkpoint_path=ckpt,
        device="cpu",
        amp_enabled=False,
        detection_config=det_cfg,
    )
    res = predictor.predict_video(
        video_path=sample,
        window_duration_sec=1.5,
        stride_sec=1.0,
        output_video_path=tmp_path / "roi_overlay.mp4",
        output_json_path=tmp_path / "roi_pred.json",
    )
    assert res.roi_tracking_enabled is True
    assert len(res.window_roi_details) == len(res.windows)
    assert res.output_video_path is not None and res.output_video_path.exists()
    assert res.output_json_path is not None and res.output_json_path.exists()
