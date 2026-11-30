"""Unit tests for ModelFactory, R3D-18 forward pass, layer freezing, and offline checkpointing."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torchvision.models.video as tv_video

from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from core.config import PreprocessingConfig
from models.checkpoint import load_model_for_inference, save_checkpoint
from models.factory import ModelFactory


def test_r3d18_forward_pass_and_multi_class_extensibility() -> None:
    assert "r3d_18" in ModelFactory.available_models()

    # Phase 1: 2 classes
    model_2 = ModelFactory.create("r3d_18", num_classes=2, pretrained=False, dropout=0.2)
    x = torch.randn(2, 3, 16, 112, 112)
    logits = model_2(x)
    assert tuple(logits.shape) == (2, 2)

    # Future phase: 7 classes via config parameter alone
    model_7 = ModelFactory.create("r3d_18", num_classes=7, pretrained=False, dropout=0.0)
    logits_7 = model_7(torch.randn(1, 3, 16, 112, 112))
    assert tuple(logits_7.shape) == (1, 7)


def test_freeze_unfreeze_backbone_and_selective_layers() -> None:
    model = ModelFactory.create("r3d_18", num_classes=2, pretrained=False)

    model.freeze_backbone()
    frozen_summary = model.parameter_summary()
    assert frozen_summary["trainable_params"] > 0
    assert frozen_summary["frozen_params"] > frozen_summary["trainable_params"]

    unfrozen = model.unfreeze_layers(["layer4"])
    assert "layer4" in unfrozen and "fc" in unfrozen
    partial_summary = model.parameter_summary()
    assert partial_summary["trainable_params"] > frozen_summary["trainable_params"]
    assert partial_summary["frozen_params"] > 0

    model.unfreeze_backbone()
    full_summary = model.parameter_summary()
    assert full_summary["frozen_params"] == 0
    assert full_summary["trainable_params"] == full_summary["total_params"]


def test_checkpoint_save_and_strictly_offline_inference_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ModelFactory.create("r3d_18", num_classes=2, pretrained=False)
    model.eval()
    class_map = ClassMapping.from_classes(["normal", "fighting"])
    prep = VideoPreprocessor(PreprocessingConfig(), is_train=False)

    ckpt_path = save_checkpoint(
        path=tmp_path / "best_model.pth",
        model=model,
        class_mapping=class_map,
        preprocessing_metadata=prep.to_metadata(),
        config_dict={"phase": "phase_1"},
        epoch=3,
        best_metric=0.88,
    )
    assert ckpt_path.exists()

    # Guard: fail immediately if load_model_for_inference ever passes weights != None
    original_r3d18 = tv_video.r3d_18

    def guarded_r3d18(*args, **kwargs):
        if kwargs.get("weights") is not None:
            raise AssertionError("Inference loader MUST NOT request pretrained weights from Internet!")
        return original_r3d18(*args, **kwargs)

    monkeypatch.setattr("models.r3d18.r3d_18", guarded_r3d18)

    bundle = load_model_for_inference(ckpt_path, device=torch.device("cpu"))
    assert bundle.class_mapping.classes == ["normal", "fighting"]

    sample = torch.randn(1, 3, 16, 112, 112)
    with torch.inference_mode():
        out_orig = model(sample)
        out_loaded = bundle.model(sample)
    assert torch.allclose(out_orig, out_loaded, atol=1e-6)
