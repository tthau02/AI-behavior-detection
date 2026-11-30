"""Integration test for ONNX export, graph validation, dynamic batching, and numerical parity."""

from __future__ import annotations

from pathlib import Path

from core.config import ONNXConfig, PreprocessingConfig
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from inference.onnx_exporter import ONNXExporter
from models.checkpoint import save_checkpoint
from models.factory import ModelFactory
from utils.io import load_json


def test_onnx_export_and_numerical_parity(tmp_path: Path) -> None:
    model = ModelFactory.create("r3d_18", num_classes=2, pretrained=False)
    class_map = ClassMapping.from_classes(["normal", "fighting"])
    prep = VideoPreprocessor(PreprocessingConfig(num_frames=16, image_size=112, resize_short_side=128))

    ckpt_path = save_checkpoint(
        path=tmp_path / "export_test.pth",
        model=model,
        class_mapping=class_map,
        preprocessing_metadata=prep.to_metadata(),
        config_dict={},
        epoch=1,
        best_metric=0.5,
    )

    onnx_cfg = ONNXConfig(
        opset_version=18,
        dynamic_batch=True,
        atol=1e-3,
        rtol=1e-3,
        verify_batch_sizes=[1, 2],
    )
    result = ONNXExporter(ckpt_path).export(
        output_path=tmp_path / "r3d18_test.onnx",
        onnx_config=onnx_cfg,
    )

    assert result.onnx_path.exists()
    assert result.metadata_path.exists()
    assert result.parity_passed is True
    assert "batch_1" in result.parity_results
    assert "batch_2" in result.parity_results
    assert result.parity_results["batch_1"]["passed"] is True
    assert result.parity_results["batch_2"]["passed"] is True

    meta = load_json(result.metadata_path)
    assert meta["class_mapping"]["classes"] == ["normal", "fighting"]
    assert meta["preprocessing"]["num_frames"] == 16
    assert meta["preprocessing"]["image_size"] == 112
    assert meta["parity_passed"] is True
