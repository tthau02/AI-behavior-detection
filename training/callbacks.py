"""Training callbacks: early stopping, CSV/JSON metrics logging, and TensorBoard integration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

from core.logging import get_logger
from utils.io import save_csv_rows, save_json_atomic

logger = get_logger(__name__)


class TrainingStatusTracker:
    """Persist lightweight live training progress atomically for the local UI dashboard."""

    def __init__(
        self,
        logs_dir: str | Path,
        filename: str = "training_status.json",
        min_write_interval_sec: float = 1.0,
    ) -> None:
        self.status_path = Path(logs_dir) / filename
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_write_interval_sec = max(0.0, float(min_write_interval_sec))
        self._last_write_monotonic = 0.0
        self._state: dict[str, Any] = {
            "status": "idle",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def update(self, force: bool = False, **fields: Any) -> None:
        """Update live status fields and flush atomically (throttled for batch updates)."""
        self._state.update(fields)
        self._state["updated_at"] = datetime.now(timezone.utc).isoformat()

        now = time.monotonic()
        if not force and (now - self._last_write_monotonic) < self.min_write_interval_sec:
            return
        self._last_write_monotonic = now
        try:
            save_json_atomic(self._state, self.status_path)
        except Exception as exc:
            logger.debug("Non-fatal status write error: %s", exc)


class EarlyStopping:
    """Stop training when the monitored validation metric stops improving."""

    def __init__(
        self,
        patience: int = 7,
        mode: str = "max",
        min_delta: float = 1e-5,
    ) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1.")
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'.")
        self.patience = int(patience)
        self.mode = mode
        self.min_delta = float(min_delta)
        self.best_score: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, value: float) -> bool:
        """Update state with latest metric value. Returns True if this is a new best."""
        if self.best_score is None:
            self.best_score = float(value)
            self.counter = 0
            return True

        improved = (
            (value > self.best_score + self.min_delta)
            if self.mode == "max"
            else (value < self.best_score - self.min_delta)
        )
        if improved:
            self.best_score = float(value)
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "patience": self.patience,
            "mode": self.mode,
            "min_delta": self.min_delta,
            "best_score": self.best_score,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        self.best_score = state.get("best_score")
        self.counter = int(state.get("counter", 0))
        self.should_stop = bool(state.get("should_stop", False))


class MetricsLogger:
    """Persist epoch training metrics to CSV, JSON, and TensorBoard."""

    def __init__(
        self,
        logs_dir: str | Path,
        tensorboard_dir: str | Path | None = None,
        tensorboard_enabled: bool = True,
        initial_history: list[dict[str, Any]] | None = None,
    ) -> None:
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.logs_dir / "training_metrics.csv"
        self.json_path = self.logs_dir / "training_metrics.json"
        self.history: list[dict[str, Any]] = list(initial_history or [])

        self._tb_writer: Any | None = None
        if tensorboard_enabled and tensorboard_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                tb_path = Path(tensorboard_dir)
                tb_path.mkdir(parents=True, exist_ok=True)
                self._tb_writer = SummaryWriter(log_dir=str(tb_path))
            except Exception as exc:
                logger.warning("TensorBoard SummaryWriter unavailable (%s); continuing with CSV/JSON.", exc)
                self._tb_writer = None

    def log_epoch(self, metrics: dict[str, Any]) -> None:
        """Append or replace metrics for an epoch and flush to CSV, JSON, and TensorBoard."""
        epoch = int(metrics["epoch"])
        # Avoid duplicate epoch rows when resuming/retrying
        self.history = [row for row in self.history if int(row["epoch"]) != epoch]
        self.history.append(dict(metrics))
        self.history.sort(key=lambda r: int(r["epoch"]))

        save_json_atomic(self.history, self.json_path)
        fieldnames = list(self.history[0].keys())
        for row in self.history:
            for k in row.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        save_csv_rows(self.history, self.csv_path, fieldnames=fieldnames)

        if self._tb_writer is not None:
            scalar_keys = [
                ("Loss/train", "train_loss"),
                ("Loss/val", "val_loss"),
                ("Accuracy/train", "train_accuracy"),
                ("Accuracy/val", "val_accuracy"),
                ("Metrics/val_macro_precision", "val_macro_precision"),
                ("Metrics/val_macro_recall", "val_macro_recall"),
                ("Metrics/val_macro_f1", "val_macro_f1"),
                ("Metrics/val_weighted_f1", "val_weighted_f1"),
                ("Optimizer/learning_rate", "learning_rate"),
                ("GPU/peak_allocated_vram_mb", "gpu_peak_allocated_mb"),
                ("GPU/reserved_vram_mb", "gpu_reserved_mb"),
            ]
            for tag, key in scalar_keys:
                if key in metrics and metrics[key] is not None:
                    self._tb_writer.add_scalar(tag, float(metrics[key]), global_step=epoch)
            self._tb_writer.flush()

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.close()
            self._tb_writer = None
