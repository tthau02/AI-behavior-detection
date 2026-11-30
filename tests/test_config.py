"""Unit tests for YAML configuration loading, inheritance, validation, and device enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from core.config import AppConfig, load_config, save_config
from core.device import resolve_device
from core.exceptions import ConfigError, CUDAUnavailableError


def test_load_rtx3070_config_inheritance(project_root: Path) -> None:
    cfg = load_config(project_root / "configs" / "rtx3070.yaml")
    assert cfg.model.architecture == "r3d_18"
    assert cfg.dataset.classes == ["normal", "fighting"]
    assert cfg.preprocessing.num_frames == 16
    assert cfg.preprocessing.image_size == 112
    assert cfg.preprocessing.channels == 3
    assert cfg.training.epochs == 30
    assert cfg.training.batch_size == 4
    assert cfg.training.grad_accum_steps == 4
    assert cfg.training.learning_rate == pytest.approx(0.0001)
    assert cfg.training.optimizer == "adamw"
    assert cfg.training.amp_enabled is True
    assert cfg.training.early_stopping_patience == 7
    assert cfg.training.num_workers == 2
    assert cfg.training.seed == 42
    assert cfg.training.device == "cuda"


def test_config_roundtrip_yaml(tmp_path: Path, project_root: Path) -> None:
    cfg = load_config(project_root / "configs" / "base.yaml")
    cfg.dataset.classes = ["normal", "fighting", "falling", "running"]
    out_yaml = save_config(cfg, tmp_path / "custom.yaml")
    reloaded = load_config(out_yaml)
    assert reloaded.dataset.classes == ["normal", "fighting", "falling", "running"]
    assert reloaded.to_dict() == cfg.to_dict()


def test_config_rejects_invalid_split_ratios(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_ratios.yaml"
    bad_yaml.write_text(
        "dataset:\n  train_ratio: 0.6\n  val_ratio: 0.3\n  test_ratio: 0.3\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="sum to 1.0"):
        load_config(bad_yaml)


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "unknown.yaml"
    bad_yaml.write_text("training:\n  not_a_real_param: 123\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown key"):
        load_config(bad_yaml)


def test_strict_cuda_enforcement_no_silent_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(CUDAUnavailableError, match="Refusing to fall back silently to CPU"):
        resolve_device("cuda")
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type == "cpu"
