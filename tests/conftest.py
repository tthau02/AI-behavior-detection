"""Shared Pytest fixtures for synthetic technical tests (NOT real behavior data)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import AppConfig, load_config
from utils.synthetic import create_synthetic_dataset, create_synthetic_video


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def base_config(project_root: Path) -> AppConfig:
    return load_config(project_root / "configs" / "rtx3070.yaml")


@pytest.fixture
def synthetic_workspace(tmp_path: Path, project_root: Path) -> tuple[AppConfig, Path]:
    """Create an isolated temporary workspace populated with synthetic test videos."""
    cfg = load_config(project_root / "configs" / "smoke_test.yaml")
    cfg.paths.raw_data_dir = str(tmp_path / "datasets" / "raw")
    cfg.paths.manifests_dir = str(tmp_path / "datasets" / "manifests")
    cfg.paths.checkpoints_dir = str(tmp_path / "checkpoints")
    cfg.paths.outputs_dir = str(tmp_path / "outputs")
    cfg.paths.logs_dir = str(tmp_path / "outputs" / "logs")
    cfg.paths.tensorboard_dir = str(tmp_path / "outputs" / "tensorboard")
    cfg.paths.events_dir = str(tmp_path / "outputs" / "events")
    cfg.training.device = "cpu"
    cfg.inference.device = "cpu"
    cfg.realtime.device = "cpu"
    cfg.model.pretrained = False
    cfg.training.num_workers = 0
    cfg.evaluation.num_workers = 0

    create_synthetic_dataset(
        raw_dir=cfg.paths.raw_data_dir,
        classes=("normal", "fighting"),
        videos_per_class=10,
        num_frames=20,
        fps=12.0,
        seed=42,
    )
    return cfg, tmp_path


@pytest.fixture
def short_synthetic_video(tmp_path: Path) -> Path:
    """Create a very short 5-frame synthetic video to verify padding."""
    return create_synthetic_video(
        output_path=tmp_path / "short_5frames.mp4",
        num_frames=5,
        fps=10.0,
        width=128,
        height=96,
        pattern="normal",
        seed=7,
    )


@pytest.fixture
def single_frame_video(tmp_path: Path) -> Path:
    """Create a 1-frame synthetic video edge case."""
    return create_synthetic_video(
        output_path=tmp_path / "single_frame.mp4",
        num_frames=1,
        fps=10.0,
        width=128,
        height=96,
        pattern="fighting",
        seed=11,
    )
