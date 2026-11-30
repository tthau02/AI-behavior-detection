"""Integration tests for smoke training, gradient accumulation, resume training, and evaluation."""

from __future__ import annotations

from pathlib import Path

from core.config import AppConfig
from data.manager import DatasetManager
from models.checkpoint import load_checkpoint
from training.engine import TrainingEngine
from training.evaluator import ModelEvaluator


def test_training_smoke_resume_and_evaluation_pipeline(
    synthetic_workspace: tuple[AppConfig, Path],
) -> None:
    cfg, tmp_path = synthetic_workspace
    # Configure 3 batches per epoch with grad_accum_steps=2 to explicitly exercise final partial window (2 + 1)
    cfg.training.batch_size = 2
    cfg.training.grad_accum_steps = 2
    cfg.training.epochs = 1
    cfg.training.smoke_test_batches = 3
    cfg.training.device = "cpu"
    cfg.training.amp_enabled = False

    manifest = DatasetManager(cfg).prepare(save=True)
    engine = TrainingEngine(config=cfg, manifest=manifest, is_synthetic_run=True)
    summary_1 = engine.fit(smoke_test_batches=3)

    assert summary_1.epochs_completed == 1
    assert summary_1.total_train_batches == 3
    assert summary_1.best_checkpoint_path is not None and summary_1.best_checkpoint_path.exists()
    assert summary_1.latest_checkpoint_path is not None and summary_1.latest_checkpoint_path.exists()

    # Check checkpoint stores all required resume fields
    ckpt = load_checkpoint(summary_1.latest_checkpoint_path)
    for key in (
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
        "epoch",
        "best_metric",
        "class_mapping",
        "config",
        "model_architecture",
        "preprocessing",
        "rng_states",
    ):
        assert key in ckpt

    # Check CSV and JSON metrics written
    assert (Path(cfg.paths.logs_dir) / "training_metrics.csv").exists()
    assert (Path(cfg.paths.logs_dir) / "training_metrics.json").exists()

    # Resume training for Epoch 2
    cfg.training.epochs = 2
    engine_resume = TrainingEngine(config=cfg, manifest=manifest, is_synthetic_run=True)
    summary_2 = engine_resume.fit(
        resume_path=summary_1.latest_checkpoint_path,
        smoke_test_batches=3,
    )
    assert summary_2.epochs_completed == 2
    assert len(summary_2.history) == 2
    assert [row["epoch"] for row in summary_2.history] == [1, 2]

    # Run standalone Evaluation on independent test split
    evaluator = ModelEvaluator(
        checkpoint_path=summary_2.best_checkpoint_path,
        config=cfg,
        device_override="cpu",
    )
    eval_result = evaluator.evaluate(
        manifest=manifest,
        split="test",
        output_dir=tmp_path / "eval_out",
        batch_size=2,
        num_workers=0,
        amp_enabled=False,
        training_metrics_json=Path(cfg.paths.logs_dir) / "training_metrics.json",
    )

    assert eval_result.metrics["num_samples"] == len(manifest.get_split_records("test"))
    assert "fighting" in eval_result.metrics["per_class"]
    assert "false_alarm_analysis" in eval_result.metrics
    for artifact_key in (
        "report_json",
        "summary_csv",
        "per_class_csv",
        "classification_report_txt",
        "confusion_matrix_png",
        "training_loss_chart",
        "validation_loss_chart",
        "accuracy_chart",
    ):
        assert artifact_key in eval_result.artifact_paths
        assert eval_result.artifact_paths[artifact_key].exists()
