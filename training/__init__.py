"""Training engine, callbacks, calibration, and evaluation pipeline."""

from training.calibration import (
    CalibrationResult,
    ModelCalibrator,
    TemperatureScaler,
    compute_calibration_metrics,
    optimize_alert_threshold,
)
from training.callbacks import EarlyStopping, MetricsLogger
from training.engine import TrainingEngine, TrainingSummary
from training.evaluator import EvaluationResult, ModelEvaluator

__all__ = [
    "CalibrationResult",
    "EarlyStopping",
    "EvaluationResult",
    "MetricsLogger",
    "ModelCalibrator",
    "ModelEvaluator",
    "TemperatureScaler",
    "TrainingEngine",
    "TrainingSummary",
    "compute_calibration_metrics",
    "optimize_alert_threshold",
]
