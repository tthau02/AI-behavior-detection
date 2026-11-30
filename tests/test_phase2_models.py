"""Phase 2 tests for expanded ModelFactory architectures (X3D-M, SlowFast, VideoMAE, R(2+1)D, Swin3D)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from core.config import PreprocessingConfig
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
import models  # noqa: F401
from models.checkpoint import load_model_for_inference, save_checkpoint
from models.factory import ModelFactory


def test_all_phase2_architectures_registered() -> None:
    available = set(ModelFactory.available_models())
    expected = {"r3d_18", "r2plus1d_18", "swin3d_t", "x3d_m", "slowfast_r50", "videomae"}
    assert expected.issubset(available)


@pytest.mark.parametrize(
    "architecture",
    ["r3d_18", "r2plus1d_18", "swin3d_t", "x3d_m", "slowfast_r50", "videomae"],
)
def test_architecture_forward_freeze_unfreeze_and_offline_checkpoint(
    architecture: str,
    tmp_path: Path,
) -> None:
    extra_kwargs = {}
    if architecture == "videomae":
        # Lightweight VideoMAE config for fast CPU unit test
        extra_kwargs = {"hidden_size": 96, "num_hidden_layers": 2, "num_attention_heads": 4}

    model = ModelFactory.create(
        architecture=architecture,
        num_classes=3,
        pretrained=False,
        **extra_kwargs,
    )
    model.eval()

    x = torch.randn(2, 3, 16, 112, 112)
    with torch.inference_mode():
        logits = model(x)
    assert tuple(logits.shape) == (2, 3)
    assert torch.isfinite(logits).all()

    # Verify freeze / selective layer unfreeze / full unfreeze contract
    model.freeze_backbone()
    s_frozen = model.parameter_summary()
    assert s_frozen["trainable_params"] > 0
    assert s_frozen["frozen_params"] > 0

    groups = model.available_layer_groups()
    target_layer = [g for g in groups if g != "fc"][-1]
    model.unfreeze_layers([target_layer])
    s_partial = model.parameter_summary()
    assert s_partial["trainable_params"] > s_frozen["trainable_params"]

    model.unfreeze_backbone()
    assert model.parameter_summary()["frozen_params"] == 0

    # Verify strictly offline checkpoint save & reload exact parity
    ckpt_path = save_checkpoint(
        path=tmp_path / f"{architecture}.pth",
        model=model,
        class_mapping=ClassMapping.from_classes(["normal", "fighting", "falling"]),
        preprocessing_metadata=VideoPreprocessor(PreprocessingConfig()).to_metadata(),
        config_dict={"model": {"architecture": architecture}},
        epoch=1,
        best_metric=0.75,
    )
    bundle = load_model_for_inference(ckpt_path, device=torch.device("cpu"))
    assert bundle.model.architecture_name == architecture
    with torch.inference_mode():
        reloaded_logits = bundle.model(x)
    assert torch.allclose(logits, reloaded_logits, atol=1e-5)
