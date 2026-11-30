"""Standalone Model Evaluation module exporting JSON, CSV, text report, and PNG charts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from core.config import AppConfig, AugmentationConfig, PreprocessingConfig
from core.constants import PRIVACY_AND_SAFETY_NOTICE
from core.device import amp_autocast, resolve_device
from core.exceptions import DatasetError
from core.logging import get_logger
from data.dataset import VideoBehaviorDataset
from data.manifest import DatasetManifest
from models.checkpoint import load_model_for_inference
from utils.io import ensure_dir, load_json, save_csv_rows, save_json_atomic
from utils.metrics import compute_classification_metrics
from utils.visualization import save_confusion_matrix_plot, save_training_charts

logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Evaluation output bundle and paths to generated report artifacts."""

    split: str
    metrics: dict[str, Any]
    output_dir: Path
    artifact_paths: dict[str, Path]


class ModelEvaluator:
    """Evaluate a locally saved checkpoint on an independent validation or test split."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        config: AppConfig | None = None,
        device_override: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config = config
        requested_device = (
            device_override
            if device_override is not None
            else (config.training.device if config is not None else "cuda")
        )
        self.device = resolve_device(requested_device)
        self.bundle = load_model_for_inference(self.checkpoint_path, device=self.device)

    def evaluate(
        self,
        manifest: DatasetManifest,
        split: str = "test",
        output_dir: str | Path | None = None,
        batch_size: int | None = None,
        num_workers: int | None = None,
        alert_class: str | None = None,
        amp_enabled: bool = True,
        training_metrics_json: str | Path | None = None,
    ) -> EvaluationResult:
        """Run strict inference_mode evaluation and save JSON, CSV, report, and PNG charts."""
        records = manifest.get_split_records(split)
        if not records:
            raise DatasetError(
                f"Split '{split}' in manifest contains 0 records; cannot run evaluation."
            )

        # Verify class alignment between checkpoint and dataset manifest
        if manifest.class_mapping.classes != self.bundle.class_mapping.classes:
            raise DatasetError(
                f"Class mismatch: checkpoint has {self.bundle.class_mapping.classes}, "
                f"manifest has {manifest.class_mapping.classes}."
            )

        prep_meta = self.bundle.checkpoint["preprocessing"]
        prep_cfg = PreprocessingConfig(
            num_frames=int(prep_meta["num_frames"]),
            image_size=int(prep_meta["image_size"]),
            resize_short_side=int(prep_meta.get("resize_short_side", 128)),
            channels=int(prep_meta.get("channels", 3)),
            clip_duration_sec=float(prep_meta.get("clip_duration_sec", 2.0)),
            pad_mode=str(prep_meta.get("pad_mode", "repeat_last")),
            mean=list(prep_meta["mean"]),
            std=list(prep_meta["std"]),
            sampling_strategy=str(prep_meta.get("sampling_strategy", "uniform")),
        )

        dataset = VideoBehaviorDataset(
            records=records,
            preprocessing=prep_cfg,
            augmentation=AugmentationConfig(enabled=False),
            is_train=False,
            skip_corrupted_on_load=False,
        )

        resolved_bs = batch_size or (self.config.evaluation.batch_size if self.config else 4)
        resolved_workers = (
            num_workers
            if num_workers is not None
            else (self.config.evaluation.num_workers if self.config else 0)
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=resolved_bs,
            shuffle=False,
            num_workers=resolved_workers,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )

        self.bundle.model.eval()
        non_blocking = self.device.type == "cuda"
        y_true: list[int] = []
        y_pred: list[int] = []
        prob_batches: list[np.ndarray] = []

        with torch.inference_mode():
            for clips, labels in tqdm(loader, desc=f"Evaluating [{split}]", dynamic_ncols=True):
                clips = clips.to(self.device, non_blocking=non_blocking)
                with amp_autocast(device=self.device, enabled=amp_enabled, dtype_name="float16"):
                    logits = self.bundle.model(clips)
                    probs = torch.softmax(logits.float(), dim=1)
                preds = probs.argmax(dim=1)
                y_true.extend(labels.tolist())
                y_pred.extend(preds.cpu().tolist())
                prob_batches.append(probs.cpu().numpy())

        y_probs = np.concatenate(prob_batches, axis=0) if prob_batches else None
        resolved_alert_class = alert_class or (
            self.config.evaluation.alert_class if self.config else "fighting"
        )
        metrics = compute_classification_metrics(
            y_true=y_true,
            y_pred=y_pred,
            class_names=self.bundle.class_mapping.classes,
            y_probs=y_probs,
            alert_class=resolved_alert_class,
        )

        out_dir = ensure_dir(
            output_dir
            if output_dir is not None
            else (self.config.evaluation.output_dir if self.config else "outputs/evaluation")
        )
        artifacts: dict[str, Path] = {}

        # 1. Full JSON report
        report_payload = {
            "split": split,
            "checkpoint": str(self.checkpoint_path.resolve()),
            "model_architecture": self.bundle.model.architecture_name,
            "model_version": self.bundle.model.model_version,
            "device": str(self.device),
            "classes": self.bundle.class_mapping.classes,
            "is_synthetic_checkpoint": bool(
                self.bundle.checkpoint.get("metadata", {}).get("is_synthetic_smoke_test", False)
            ),
            "notice": PRIVACY_AND_SAFETY_NOTICE,
            "metrics": metrics,
        }
        artifacts["report_json"] = save_json_atomic(report_payload, out_dir / "evaluation_report.json")

        # 2. Summary CSV
        false_alarm = metrics.get("false_alarm_analysis", {})
        summary_row = {
            "split": split,
            "num_samples": metrics["num_samples"],
            "accuracy": round(metrics["accuracy"], 6),
            "macro_precision": round(metrics["macro_precision"], 6),
            "macro_recall": round(metrics["macro_recall"], 6),
            "macro_f1": round(metrics["macro_f1"], 6),
            "weighted_f1": round(metrics["weighted_f1"], 6),
            "roc_auc": round(metrics["roc_auc"], 6) if metrics["roc_auc"] is not None else "",
            "alert_class": false_alarm.get("alert_class", ""),
            "alert_false_positives": false_alarm.get("false_positives", ""),
            "alert_false_negatives": false_alarm.get("false_negatives", ""),
            "alert_false_positive_rate": (
                round(false_alarm["false_positive_rate"], 6)
                if "false_positive_rate" in false_alarm
                else ""
            ),
        }
        artifacts["summary_csv"] = save_csv_rows([summary_row], out_dir / "evaluation_summary.csv")

        # 3. Per-class CSV
        per_class_rows = [
            {"class_name": cls_name, **stats}
            for cls_name, stats in metrics["per_class"].items()
        ]
        if per_class_rows:
            artifacts["per_class_csv"] = save_csv_rows(per_class_rows, out_dir / "per_class_metrics.csv")

        # 4. Classification report text
        report_txt = out_dir / "classification_report.txt"
        report_txt.write_text(
            f"Evaluation Split: {split}\n"
            f"Checkpoint: {self.checkpoint_path}\n"
            f"Accuracy: {metrics['accuracy']:.4f}\n"
            f"Macro F1: {metrics['macro_f1']:.4f}\n"
            f"Weighted F1: {metrics['weighted_f1']:.4f}\n"
            f"ROC-AUC: {metrics['roc_auc']} ({metrics['roc_auc_note']})\n\n"
            f"{metrics['classification_report_text']}\n",
            encoding="utf-8",
        )
        artifacts["classification_report_txt"] = report_txt

        # 5. Confusion matrix PNG
        artifacts["confusion_matrix_png"] = save_confusion_matrix_plot(
            cm=metrics["confusion_matrix"],
            class_names=self.bundle.class_mapping.classes,
            output_path=out_dir / "confusion_matrix.png",
            title=f"Confusion Matrix ({split} split)",
        )

        # 6. Training history charts (from explicit JSON path or checkpoint history)
        history: list[dict[str, Any]] = []
        if training_metrics_json is not None and Path(training_metrics_json).exists():
            history = list(load_json(training_metrics_json))
        elif self.bundle.checkpoint.get("history"):
            history = list(self.bundle.checkpoint["history"])
        if history:
            chart_paths = save_training_charts(history, out_dir)
            artifacts.update(chart_paths)

        logger.info(
            "Evaluation [%s] complete: samples=%d accuracy=%.4f macro_f1=%.4f weighted_f1=%.4f roc_auc=%s",
            split,
            metrics["num_samples"],
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["weighted_f1"],
            f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A",
        )
        return EvaluationResult(
            split=split,
            metrics=metrics,
            output_dir=out_dir,
            artifact_paths=artifacts,
        )
