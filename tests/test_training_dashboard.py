"""Unit & integration tests for the simple Training Progress Dashboard and live status tracker."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from core.config import AppConfig
from data.manager import DatasetManager
from services.training_dashboard import create_training_dashboard_app
from training.engine import TrainingEngine


def test_training_dashboard_idle_state_and_log_redaction(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    ckpts_dir = tmp_path / "checkpoints"
    logs_dir.mkdir(parents=True)
    (logs_dir / "behavior_detection.log").write_text(
        "INFO | Connected rtsp://admin:MySecret99@192.168.1.5:554/stream\n",
        encoding="utf-8",
    )

    app = create_training_dashboard_app(logs_dir=logs_dir, checkpoints_dir=ckpts_dir)
    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert "Theo dõi Huấn luyện Model" in html_resp.text
        assert "api/training/state" in html_resp.text

        state_resp = client.get("/api/training/state")
        assert state_resp.status_code == 200
        payload = state_resp.json()
        assert payload["status"]["status"] == "idle"
        assert payload["history"] == []
        assert payload["checkpoints"]["best"]["exists"] is False
        assert len(payload["recent_logs"]) == 1
        assert "MySecret99" not in payload["recent_logs"][0]


def test_training_dashboard_reflects_real_engine_run(
    synthetic_workspace: tuple[AppConfig, Path],
) -> None:
    cfg, _ = synthetic_workspace
    cfg.training.device = "cpu"
    cfg.training.amp_enabled = False
    cfg.training.epochs = 2
    cfg.training.batch_size = 2
    cfg.training.smoke_test_batches = 2

    manifest = DatasetManager(cfg).prepare(save=True)
    TrainingEngine(cfg, manifest, is_synthetic_run=True).fit(smoke_test_batches=2)

    status_file = Path(cfg.paths.logs_dir) / "training_status.json"
    assert status_file.exists()

    app = create_training_dashboard_app(
        logs_dir=cfg.paths.logs_dir,
        checkpoints_dir=cfg.paths.checkpoints_dir,
    )
    with TestClient(app) as client:
        data = client.get("/api/training/state").json()
        assert data["status"]["status"] == "completed"
        assert data["status"]["epochs_completed"] == 2
        assert data["status"]["total_epochs"] == 2
        assert data["status"]["architecture"] == "r3d_18"
        assert len(data["history"]) == 2
        assert data["checkpoints"]["best"]["exists"] is True
        assert data["checkpoints"]["latest"]["exists"] is True
