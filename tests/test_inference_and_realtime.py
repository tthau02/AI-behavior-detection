"""Unit & integration tests for sliding window prediction, smoothing, cooldown, realtime, and privacy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.config import PreprocessingConfig, RealtimeConfig
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from data.video_io import compute_sliding_windows
from inference.postprocess import EventDetector, PredictionSmoother, apply_confidence_threshold
from inference.predictor import VideoPredictor
from inference.realtime import RealtimeDetector
from models.checkpoint import save_checkpoint
from models.factory import ModelFactory
from utils.privacy import redact_stream_url, redact_text_credentials
from utils.synthetic import create_synthetic_video


def test_sliding_window_boundaries() -> None:
    # Exact multiple
    w1 = compute_sliding_windows(duration_sec=4.0, window_duration_sec=2.0, stride_sec=1.0)
    assert w1 == [(0.0, 2.0), (1.0, 3.0), (2.0, 4.0)]

    # Tail coverage for non-multiple duration
    w2 = compute_sliding_windows(duration_sec=4.5, window_duration_sec=2.0, stride_sec=1.0)
    assert w2[-1] == (2.5, 4.5)

    # Video shorter than window duration
    w3 = compute_sliding_windows(duration_sec=0.8, window_duration_sec=2.0, stride_sec=1.0)
    assert w3 == [(0.0, 0.8)]


def test_confidence_threshold_and_prediction_smoothing() -> None:
    classes = ["normal", "fighting"]

    lbl, raw, conf, is_unc, _ = apply_confidence_threshold([0.55, 0.45], classes, threshold=0.65)
    assert lbl == "uncertain"
    assert raw == "normal"
    assert is_unc is True
    assert conf == pytest.approx(0.55)

    smoother = PredictionSmoother(classes=classes, window_size=3, method="prob_average", confidence_threshold=0.65)
    # 1st window noisy fighting spike, followed by two strong normal windows
    smoother.update([0.20, 0.80])
    smoother.update([0.90, 0.10])
    pred, _, conf_s, is_unc_s, _ = smoother.update([0.95, 0.05])
    assert pred == "normal"
    assert is_unc_s is False
    assert conf_s > 0.65

    # Majority vote mode
    voter = PredictionSmoother(classes=classes, window_size=3, method="majority_vote", confidence_threshold=0.60)
    voter.update([0.1, 0.9])
    voter.update([0.9, 0.1])
    voted_lbl, _, _, _, _ = voter.update([0.1, 0.9])
    assert voted_lbl == "fighting"


def test_event_detector_consecutive_and_cooldown() -> None:
    detector = EventDetector(
        alert_classes=["fighting"],
        min_consecutive_detections=2,
        cooldown_sec=10.0,
    )
    probs = {"normal": 0.1, "fighting": 0.9}

    # 1st detection: below min_consecutive_detections -> no event
    assert detector.evaluate("fighting", 0.9, probs, timestamp_sec=1.0, source="cam0") is None
    # 2nd consecutive detection -> emits event
    evt1 = detector.evaluate("fighting", 0.9, probs, timestamp_sec=2.0, source="cam0")
    assert evt1 is not None
    assert evt1.label == "fighting"
    assert evt1.consecutive_count == 2

    # 3rd detection within cooldown (t=5.0 < 2.0 + 10.0) -> suppressed
    assert detector.evaluate("fighting", 0.92, probs, timestamp_sec=5.0, source="cam0") is None

    # After cooldown expires (t=13.0 >= 12.0) -> emits second event
    evt2 = detector.evaluate("fighting", 0.91, probs, timestamp_sec=13.0, source="cam0")
    assert evt2 is not None

    # Normal resets consecutive streak
    assert detector.evaluate("normal", 0.95, {"normal": 0.95, "fighting": 0.05}, timestamp_sec=14.0, source="cam0") is None
    assert detector.current_streak("fighting") == 0


def test_rtsp_credential_redaction() -> None:
    raw = "rtsp://admin:SuperSecret123@192.168.1.50:554/stream1"
    redacted = redact_stream_url(raw)
    assert "SuperSecret123" not in redacted
    assert "admin" not in redacted
    assert "192.168.1.50:554/stream1" in redacted

    log_msg = f"Failed connecting to {raw} after timeout"
    cleaned = redact_text_credentials(log_msg)
    assert "SuperSecret123" not in cleaned


def test_video_predictor_and_headless_realtime_pipeline(tmp_path: Path) -> None:
    # Save a local lightweight R3D-18 checkpoint (untrained weights; technical pipeline test only)
    model = ModelFactory.create("r3d_18", num_classes=2, pretrained=False)
    class_map = ClassMapping.from_classes(["normal", "fighting"])
    prep = VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64, resize_short_side=72))
    ckpt_path = save_checkpoint(
        path=tmp_path / "test_model.pth",
        model=model,
        class_mapping=class_map,
        preprocessing_metadata=prep.to_metadata(),
        config_dict={},
        epoch=1,
        best_metric=0.5,
    )

    sample_video = create_synthetic_video(
        tmp_path / "sample.mp4",
        num_frames=36,
        fps=12.0,
        width=128,
        height=96,
        pattern="fighting",
        seed=5,
    )

    predictor = VideoPredictor(checkpoint_path=ckpt_path, device="cpu", amp_enabled=False)
    pred_res = predictor.predict_video(
        video_path=sample_video,
        window_duration_sec=2.0,
        stride_sec=1.0,
        confidence_threshold=0.65,
        output_video_path=tmp_path / "overlay.mp4",
        output_json_path=tmp_path / "prediction.json",
    )
    assert len(pred_res.windows) >= 2
    assert pred_res.output_video_path is not None and pred_res.output_video_path.exists()
    assert pred_res.output_json_path is not None and pred_res.output_json_path.exists()

    rt_cfg = RealtimeConfig(
        device="cpu",
        clip_duration_sec=1.0,
        max_buffer_frames=60,
        inference_interval_sec=0.1,
        smoothing_window=2,
        min_consecutive_detections=1,
        event_cooldown_sec=0.0,
        display_window=False,
        amp_enabled=False,
    )
    rt = RealtimeDetector(
        checkpoint_path=ckpt_path,
        realtime_config=rt_cfg,
        events_dir=tmp_path / "events",
        device_override="cpu",
    )
    rt_summary = rt.run(
        source=str(sample_video),
        display=False,
        max_inferences=3,
        max_duration_sec=5.0,
        pace_file_playback=False,
    )
    assert rt_summary.total_inferences >= 1
    assert rt_summary.avg_inference_latency_ms > 0.0
