"""Unit & integration tests for slim checkpoints, ONNX INT8 quantization, EMA smoothing, & CPU opts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from core.config import DetectionTrackingConfig, ONNXConfig, PreprocessingConfig, RealtimeConfig
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from inference.accelerators import ONNXRuntimeBehaviorRunner
from inference.onnx_exporter import ONNXExporter
from inference.postprocess import PredictionSmoother
from inference.quantizer import quantize_onnx_model
from inference.realtime import RealtimeDetector
from models.checkpoint import export_inference_checkpoint, load_model_for_inference, save_checkpoint
from models.factory import ModelFactory
from tracking.detector import BasePersonDetector, Detection
from tracking.roi import InteractionROICropper
from utils.synthetic import create_synthetic_video


def test_slim_inference_checkpoint_strips_optimizer_state(tmp_path: Path) -> None:
    model = ModelFactory.create("r3d_18", num_classes=2, pretrained=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # Run one dummy step so AdamW populates exp_avg & exp_avg_sq (~2x model size)
    loss = model(torch.randn(1, 3, 4, 32, 32)).sum()
    loss.backward()
    opt.step()

    full_ckpt = save_checkpoint(
        path=tmp_path / "full.pth",
        model=model,
        class_mapping=ClassMapping.from_classes(["normal", "shoplifting"]),
        preprocessing_metadata=VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64)).to_metadata(),
        config_dict={},
        epoch=1,
        best_metric=0.8,
        optimizer=opt,
    )

    slim_fp32_info = export_inference_checkpoint(full_ckpt, tmp_path / "slim_fp32.pth", fp16=False)
    slim_fp16_info = export_inference_checkpoint(full_ckpt, tmp_path / "slim_fp16.pth", fp16=True)

    assert slim_fp32_info["compression_ratio"] > 2.0
    assert slim_fp16_info["compression_ratio"] > 4.5

    bundle = load_model_for_inference(tmp_path / "slim_fp16.pth", device=torch.device("cpu"))
    assert bundle.class_mapping.classes == ["normal", "shoplifting"]
    out = bundle.model(torch.randn(1, 3, 8, 64, 64))
    assert tuple(out.shape) == (1, 2)


def test_onnx_static_int8_quantization_shrinks_model_and_runs_cpu(tmp_path: Path) -> None:
    model = ModelFactory.create("x3d_m", num_classes=2, pretrained=False)
    prep = VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64, resize_short_side=72))
    ckpt = save_checkpoint(
        path=tmp_path / "x3d_test.pth",
        model=model,
        class_mapping=ClassMapping.from_classes(["normal", "shoplifting"]),
        preprocessing_metadata=prep.to_metadata(),
        config_dict={},
        epoch=1,
        best_metric=0.7,
    )
    exp = ONNXExporter(ckpt).export(
        output_path=tmp_path / "x3d_fp32.onnx",
        onnx_config=ONNXConfig(opset_version=18, dynamic_batch=True, verify_batch_sizes=[1]),
    )
    qres = quantize_onnx_model(
        onnx_path=exp.onnx_path,
        output_path=tmp_path / "x3d_int8.onnx",
        mode="static_qdq",
        num_calibration_samples=4,
        cpu_threads=2,
        benchmark_runs=3,
    )
    assert qres.quantized_onnx.exists()
    assert qres.metadata_path.exists()
    assert qres.quantized_size_mb < qres.source_size_mb
    assert qres.compression_ratio >= 2.0

    runner = ONNXRuntimeBehaviorRunner(qres.quantized_onnx, use_cuda=False, require_cuda=False, cpu_threads=2)
    probs = runner.predict_proba(np.random.randn(1, 3, 8, 64, 64).astype(np.float32))
    assert probs.shape == (1, 2)
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)


def test_ema_smoother_responds_faster_than_equal_average() -> None:
    classes = ["normal", "shoplifting"]
    ema = PredictionSmoother(classes=classes, window_size=3, method="ema", ema_alpha=0.7, confidence_threshold=0.60)
    avg = PredictionSmoother(classes=classes, window_size=3, method="prob_average", confidence_threshold=0.60)

    for _ in range(2):
        ema.update([0.90, 0.10])
        avg.update([0.90, 0.10])

    # Sudden strong shoplifting onset on window 3
    lbl_ema, _, conf_ema, _, _ = ema.update([0.05, 0.95])
    lbl_avg, _, conf_avg, _, _ = avg.update([0.05, 0.95])
    assert lbl_ema == "shoplifting"
    assert conf_ema > 0.65
    assert lbl_avg == "uncertain" or lbl_avg == "normal"
    assert conf_ema > conf_avg


def test_detect_stride_reduces_detector_calls() -> None:
    class _CountingDetector(BasePersonDetector):
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
            self.calls += 1
            return [Detection(20, 20, 90, 110, confidence=0.9)]

    det = _CountingDetector()
    cropper = InteractionROICropper(
        config=DetectionTrackingConfig(enabled=True, detect_stride=4, min_roi_size=32),
        detector=det,
    )
    rois, _ = cropper.extract_clip_rois(np.zeros((16, 120, 160, 3), dtype=np.uint8))
    assert len(rois) == 1
    # Frames 0, 4, 8, 12, 15 -> 5 calls instead of 16!
    assert det.calls == 5


def test_motion_gate_skips_static_frames_in_realtime(tmp_path: Path) -> None:
    model = ModelFactory.create("x3d_m", num_classes=2, pretrained=False)
    prep = VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64, resize_short_side=72))
    ckpt = save_checkpoint(
        path=tmp_path / "gate_test.pth",
        model=model,
        class_mapping=ClassMapping.from_classes(["normal", "shoplifting"]),
        preprocessing_metadata=prep.to_metadata(),
        config_dict={},
        epoch=1,
        best_metric=0.7,
    )
    # Perfectly static synthetic clip -> motion score == 0.0 < threshold 2.0
    static_clip = np.full((8, 64, 64, 3), 120, dtype=np.uint8)
    rt = RealtimeDetector(
        checkpoint_path=ckpt,
        realtime_config=RealtimeConfig(
            device="cpu",
            amp_enabled=False,
            motion_gate_threshold=2.0,
            display_window=False,
        ),
        events_dir=tmp_path / "events",
        device_override="cpu",
    )
    probs, latency_ms, _ = rt._infer_clip(static_clip)
    assert probs[0] == pytest.approx(1.0)
    assert latency_ms < 5.0
