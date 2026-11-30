"""Phase 2 tests for Temperature Scaling calibration and validation-only threshold optimization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from core.config import AppConfig, CalibrationConfig
from core.exceptions import CalibrationError, ConfigError
from data.manager import DatasetManager
from inference.predictor import VideoPredictor
from training.calibration import (
    ModelCalibrator,
    TemperatureScaler,
    compute_calibration_metrics,
    optimize_alert_threshold,
)
from training.engine import TrainingEngine
from utils.synthetic import create_synthetic_video


def test_temperature_scaling_reduces_nll_and_preserves_argmax() -> None:
    rng = np.random.default_rng(7)
    # True calibrated latent logits z; labels sampled from true softmax(z);
    # observed model logits are overconfident (5.0 * z) -> true optimal T ≈ 5.0
    true_z = rng.standard_normal((500, 2)).astype(np.float32)
    true_p1 = 1.0 / (1.0 + np.exp(-(true_z[:, 1] - true_z[:, 0])))
    true_labels = (rng.random(500) < true_p1).astype(np.int64)
    overconfident_logits = true_z * 5.0

    logits_t = torch.from_numpy(overconfident_logits)
    labels_t = torch.from_numpy(true_labels)

    probs_before = F.softmax(logits_t, dim=1).numpy()
    m_before = compute_calibration_metrics(probs_before, true_labels)

    scaler = TemperatureScaler(init_temperature=1.0)
    stats = scaler.fit(logits_t, labels_t)
    assert scaler.temperature > 2.5
    assert stats["nll_after"] < stats["nll_before"]

    with torch.no_grad():
        scaled_logits = scaler(logits_t)
        probs_after = F.softmax(scaled_logits, dim=1).numpy()
    m_after = compute_calibration_metrics(probs_after, true_labels)

    assert m_after["nll"] < m_before["nll"]
    assert m_after["brier_score"] < m_before["brier_score"]
    assert m_after["ece"] < m_before["ece"]
    # Argmax ranking must be invariant under positive scalar temperature scaling
    assert np.array_equal(np.argmax(probs_before, axis=1), np.argmax(probs_after, axis=1))


def test_optimize_alert_threshold_respects_max_fpr() -> None:
    # 100 normal (class 0) + 100 fighting (class 1)
    labels = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    rng = np.random.default_rng(42)
    p_fight_normal = rng.uniform(0.05, 0.72, size=100)
    p_fight_true = rng.uniform(0.55, 0.98, size=100)
    p_fight = np.concatenate([p_fight_normal, p_fight_true])
    probs = np.stack([1.0 - p_fight, p_fight], axis=1)

    opt = optimize_alert_threshold(
        probs=probs,
        labels=labels,
        alert_class_idx=1,
        max_fpr=0.05,
        min_threshold=0.20,
        max_threshold=0.95,
        step=0.01,
    )
    assert opt["constraint_satisfied"] is True
    assert opt["at_recommended_threshold"]["fpr"] <= 0.05
    assert opt["recommended_threshold"] >= 0.65


def test_calibration_rejects_test_split_to_prevent_leakage() -> None:
    cfg = AppConfig()
    cfg.calibration.split = "test"
    with pytest.raises(ConfigError, match="MUST NOT be 'test'"):
        cfg.validate()


def test_end_to_end_model_calibration_and_predictor_integration(
    synthetic_workspace: tuple[AppConfig, Path],
) -> None:
    cfg, tmp_path = synthetic_workspace
    cfg.training.epochs = 1
    cfg.training.batch_size = 2
    cfg.training.smoke_test_batches = 2
    cfg.training.device = "cpu"
    cfg.training.amp_enabled = False

    manifest = DatasetManager(cfg).prepare(save=True)
    summary = TrainingEngine(cfg, manifest, is_synthetic_run=True).fit(smoke_test_batches=2)
    assert summary.best_checkpoint_path is not None

    calibrator = ModelCalibrator(summary.best_checkpoint_path, config=cfg, device_override="cpu")
    with pytest.raises(CalibrationError, match="test"):
        calibrator.calibrate(manifest=manifest, calibration_config=CalibrationConfig(split="test"))

    cal_ckpt = tmp_path / "best_calibrated.pth"
    cal_res = calibrator.calibrate(
        manifest=manifest,
        calibration_config=CalibrationConfig(
            split="val",
            alert_class="fighting",
            max_fpr=0.10,
            output_dir=str(tmp_path / "cal_out"),
        ),
        output_checkpoint_path=cal_ckpt,
        batch_size=2,
        num_workers=0,
        amp_enabled=False,
    )

    assert cal_ckpt.exists()
    assert cal_res.temperature > 0.0
    for key in ("report_json", "threshold_sweep_csv", "reliability_diagram_png", "threshold_curve_png"):
        assert cal_res.artifact_paths[key].exists()

    # Verify VideoPredictor automatically picks up calibrated temperature & threshold
    sample = create_synthetic_video(tmp_path / "cal_sample.mp4", num_frames=20, fps=10.0)
    predictor = VideoPredictor(checkpoint_path=cal_ckpt, device="cpu", amp_enabled=False)
    assert predictor.runner.temperature == pytest.approx(cal_res.temperature, rel=1e-4)
    assert predictor.runner.recommended_threshold == pytest.approx(cal_res.recommended_threshold, abs=1e-4)
    pred = predictor.predict_video(sample)
    assert pred.temperature == pytest.approx(cal_res.temperature, rel=1e-4)
    assert pred.confidence_threshold == pytest.approx(cal_res.recommended_threshold, abs=1e-4)
