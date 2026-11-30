"""Probability calibration (Temperature Scaling) and validation-only threshold optimization."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from core.config import AppConfig, AugmentationConfig, CalibrationConfig, PreprocessingConfig
from core.device import amp_autocast, resolve_device
from core.exceptions import CalibrationError
from core.logging import get_logger
from data.dataset import VideoBehaviorDataset
from data.manifest import DatasetManifest
from models.checkpoint import load_model_for_inference
from utils.io import ensure_dir, save_csv_rows, save_json_atomic
from utils.visualization import save_reliability_diagram, save_threshold_curve_plot

logger = get_logger(__name__)


class TemperatureScaler(nn.Module):
    """Post-hoc single-parameter temperature scaling (Guo et al., ICML 2017).

    Divides raw model logits by learned scalar T > 0 before softmax without
    altering argmax class ordering, strictly calibrating probability confidence.
    """

    def __init__(self, init_temperature: float = 1.0, min_t: float = 0.05, max_t: float = 20.0) -> None:
        super().__init__()
        if init_temperature <= 0:
            raise CalibrationError(f"init_temperature must be > 0, got {init_temperature}.")
        self.min_t = float(min_t)
        self.max_t = float(max_t)
        self.log_temperature = nn.Parameter(
            torch.tensor([float(np.log(init_temperature))], dtype=torch.float32)
        )

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(self.min_t, self.max_t).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(self.min_t, self.max_t)
        return logits / temp

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        lr: float = 0.05,
        max_iter: int = 200,
    ) -> dict[str, float]:
        """Fit temperature T by minimizing Negative Log-Likelihood on validation logits."""
        if logits.ndim != 2 or logits.size(0) == 0:
            raise CalibrationError(f"Expected 2D non-empty logits [N, C], got {tuple(logits.shape)}.")
        if labels.ndim != 1 or labels.size(0) != logits.size(0):
            raise CalibrationError("Labels shape must match logits batch dimension.")

        logits_cpu = logits.detach().float().cpu()
        labels_cpu = labels.detach().long().cpu()
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            nll_before = float(criterion(logits_cpu, labels_cpu).item())

        optimizer = torch.optim.LBFGS(
            [self.log_temperature],
            lr=float(lr),
            max_iter=int(max_iter),
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(self.forward(logits_cpu), labels_cpu)
            loss.backward()
            return loss

        try:
            optimizer.step(closure)
        except Exception:
            # Safe fallback to Adam if L-BFGS line search struggles on tiny validation sets
            adam = torch.optim.Adam([self.log_temperature], lr=float(lr))
            for _ in range(int(max_iter)):
                adam.zero_grad()
                loss = criterion(self.forward(logits_cpu), labels_cpu)
                loss.backward()
                adam.step()

        with torch.no_grad():
            nll_after = float(criterion(self.forward(logits_cpu), labels_cpu).item())

        # Never accept a degenerate optimization that worsens NLL
        if not np.isfinite(nll_after) or nll_after > nll_before + 1e-6:
            with torch.no_grad():
                self.log_temperature.fill_(0.0)
            nll_after = nll_before

        return {
            "temperature": round(self.temperature, 6),
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_after, 6),
        }


def compute_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE, MCE, Brier Score, NLL, and reliability bins."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    n_samples, num_classes = probs_arr.shape
    if n_samples == 0:
        raise CalibrationError("Cannot compute calibration metrics on 0 samples.")

    confidences = np.max(probs_arr, axis=1)
    predictions = np.argmax(probs_arr, axis=1)
    accuracies = (predictions == labels_arr).astype(np.float64)

    # NLL
    clipped_true_probs = np.clip(probs_arr[np.arange(n_samples), labels_arr], 1e-12, 1.0)
    nll = float(-np.mean(np.log(clipped_true_probs)))

    # Multi-class Brier score
    one_hot = np.zeros((n_samples, num_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), labels_arr] = 1.0
    brier_score = float(np.mean(np.sum((probs_arr - one_hot) ** 2, axis=1)))

    # Reliability bins, ECE, MCE
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, Any]] = []
    for i in range(num_bins):
        lo = float(bin_edges[i])
        hi = float(bin_edges[i + 1])
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_samples) * gap
            mce = max(mce, gap)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
            gap = 0.0
        bins_out.append(
            {
                "bin_index": i,
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "count": count,
                "avg_confidence": round(avg_conf, 6),
                "accuracy": round(avg_acc, 6),
                "calibration_gap": round(gap, 6),
            }
        )

    return {
        "num_samples": int(n_samples),
        "accuracy": round(float(accuracies.mean()), 6),
        "nll": round(nll, 6),
        "brier_score": round(brier_score, 6),
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "reliability_bins": bins_out,
    }


def optimize_alert_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    alert_class_idx: int,
    max_fpr: float = 0.05,
    min_threshold: float = 0.10,
    max_threshold: float = 0.98,
    step: float = 0.01,
    optimize_metric: str = "f1_with_max_fpr",
) -> dict[str, Any]:
    """Sweep confidence thresholds on calibrated validation probabilities to curb false alarms.

    Decision rule evaluated per candidate threshold `thr`:
        alert_triggered = (argmax(probs) == alert_class_idx) and (probs[alert_class_idx] >= thr)
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    y_true_alert = (labels_arr == alert_class_idx).astype(np.int64)
    argmax_cls = np.argmax(probs_arr, axis=1)
    alert_probs = probs_arr[:, alert_class_idx]

    num_steps = max(2, int(round((max_threshold - min_threshold) / max(1e-4, step))) + 1)
    thresholds = np.linspace(min_threshold, max_threshold, num_steps)

    sweep: list[dict[str, Any]] = []
    for thr in thresholds:
        y_pred_alert = ((argmax_cls == alert_class_idx) & (alert_probs >= thr)).astype(np.int64)
        tp = int(((y_true_alert == 1) & (y_pred_alert == 1)).sum())
        fp = int(((y_true_alert == 0) & (y_pred_alert == 1)).sum())
        fn = int(((y_true_alert == 1) & (y_pred_alert == 0)).sum())
        tn = int(((y_true_alert == 0) & (y_pred_alert == 0)).sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        youden_j = recall - fpr

        sweep.append(
            {
                "threshold": round(float(thr), 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1_score": round(f1, 6),
                "fpr": round(fpr, 6),
                "fnr": round(fnr, 6),
                "youden_j": round(youden_j, 6),
            }
        )

    feasible = [row for row in sweep if row["fpr"] <= max_fpr + 1e-9]
    constraint_satisfied = len(feasible) > 0
    pool = feasible if constraint_satisfied else sweep

    if optimize_metric == "youden_j":
        best_row = max(pool, key=lambda r: (r["youden_j"], r["f1_score"], -r["fpr"], r["threshold"]))
    elif optimize_metric == "recall_with_max_fpr":
        best_row = max(pool, key=lambda r: (r["recall"], r["precision"], -r["fpr"], r["threshold"]))
    else:
        # Default: f1_with_max_fpr -> maximize F1 among thresholds honoring max_fpr, breaking ties toward lower FPR & higher precision
        if constraint_satisfied:
            best_row = max(
                pool,
                key=lambda r: (r["f1_score"], r["precision"], -r["fpr"], r["threshold"]),
            )
        else:
            best_row = min(pool, key=lambda r: (r["fpr"], -r["f1_score"], -r["threshold"]))

    return {
        "recommended_threshold": best_row["threshold"],
        "optimize_metric": optimize_metric,
        "max_fpr_target": float(max_fpr),
        "constraint_satisfied": constraint_satisfied,
        "at_recommended_threshold": best_row,
        "sweep": sweep,
    }


@dataclass
class CalibrationResult:
    """Result payload produced by ModelCalibrator."""

    split: str
    temperature: float
    recommended_threshold: float
    alert_class: str
    before_metrics: dict[str, Any]
    after_metrics: dict[str, Any]
    threshold_optimization: dict[str, Any]
    output_dir: Path
    calibrated_checkpoint_path: Path | None
    artifact_paths: dict[str, Path]


class ModelCalibrator:
    """Calibrate checkpoint probabilities on Validation split (NEVER Test split)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        config: AppConfig | None = None,
        device_override: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config = config
        req_dev = (
            device_override
            if device_override is not None
            else (config.training.device if config is not None else "cuda")
        )
        self.device = resolve_device(req_dev)
        self.bundle = load_model_for_inference(self.checkpoint_path, device=self.device)

    def calibrate(
        self,
        manifest: DatasetManifest,
        calibration_config: CalibrationConfig | None = None,
        output_checkpoint_path: str | Path | None = None,
        batch_size: int | None = None,
        num_workers: int | None = None,
        amp_enabled: bool = True,
    ) -> CalibrationResult:
        cal_cfg = calibration_config or (
            self.config.calibration if self.config is not None else CalibrationConfig()
        )
        if cal_cfg.split == "test":
            raise CalibrationError(
                "Refusing to calibrate on 'test' split (data leakage). Use 'val' split only."
            )

        records = manifest.get_split_records(cal_cfg.split)
        if not records:
            raise CalibrationError(
                f"Split '{cal_cfg.split}' contains 0 records; cannot perform calibration."
            )

        classes = self.bundle.class_mapping.classes
        alert_class = cal_cfg.alert_class if cal_cfg.alert_class in classes else classes[-1]
        alert_class_idx = classes.index(alert_class)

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

        logits_list: list[torch.Tensor] = []
        labels_list: list[torch.Tensor] = []
        non_blocking = self.device.type == "cuda"

        self.bundle.model.eval()
        with torch.inference_mode():
            for clips, labels in tqdm(loader, desc=f"Calibrating [{cal_cfg.split}]", dynamic_ncols=True):
                clips = clips.to(self.device, non_blocking=non_blocking)
                with amp_autocast(device=self.device, enabled=amp_enabled, dtype_name="float16"):
                    logits = self.bundle.model(clips)
                logits_list.append(logits.float().cpu())
                labels_list.append(labels.long().cpu())

        all_logits = torch.cat(logits_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)

        probs_before = F.softmax(all_logits, dim=1).numpy()
        labels_np = all_labels.numpy()
        before_metrics = compute_calibration_metrics(probs_before, labels_np, num_bins=cal_cfg.num_bins)

        scaler = TemperatureScaler(init_temperature=1.0)
        fit_stats = scaler.fit(
            logits=all_logits,
            labels=all_labels,
            lr=cal_cfg.lr,
            max_iter=cal_cfg.max_iter,
        )
        learned_temp = scaler.temperature

        with torch.no_grad():
            scaled_logits = scaler(all_logits)
            probs_after = F.softmax(scaled_logits, dim=1).numpy()

        after_metrics = compute_calibration_metrics(probs_after, labels_np, num_bins=cal_cfg.num_bins)
        threshold_opt = optimize_alert_threshold(
            probs=probs_after,
            labels=labels_np,
            alert_class_idx=alert_class_idx,
            max_fpr=cal_cfg.max_fpr,
            min_threshold=cal_cfg.min_threshold,
            max_threshold=cal_cfg.max_threshold,
            step=cal_cfg.threshold_step,
            optimize_metric=cal_cfg.optimize_metric,
        )
        recommended_thr = float(threshold_opt["recommended_threshold"])

        out_dir = ensure_dir(cal_cfg.output_dir)
        artifacts: dict[str, Path] = {}

        calibration_block = {
            "calibrated_at": datetime.now(timezone.utc).isoformat(),
            "calibrated_on_split": cal_cfg.split,
            "temperature": round(learned_temp, 6),
            "alert_class": alert_class,
            "recommended_confidence_threshold": round(recommended_thr, 4),
            "max_fpr_target": float(cal_cfg.max_fpr),
            "nll_before": before_metrics["nll"],
            "nll_after": after_metrics["nll"],
            "ece_before": before_metrics["ece"],
            "ece_after": after_metrics["ece"],
            "brier_before": before_metrics["brier_score"],
            "brier_after": after_metrics["brier_score"],
            "fit_stats": fit_stats,
        }

        report_payload = {
            "checkpoint": str(self.checkpoint_path.resolve()),
            "model_architecture": self.bundle.model.architecture_name,
            "classes": classes,
            "calibration": calibration_block,
            "before_calibration": before_metrics,
            "after_calibration": after_metrics,
            "threshold_optimization": {
                k: v for k, v in threshold_opt.items() if k != "sweep"
            },
        }
        artifacts["report_json"] = save_json_atomic(report_payload, out_dir / "calibration_report.json")
        artifacts["threshold_sweep_csv"] = save_csv_rows(
            threshold_opt["sweep"], out_dir / "threshold_sweep.csv"
        )
        artifacts["reliability_diagram_png"] = save_reliability_diagram(
            before_bins=before_metrics["reliability_bins"],
            after_bins=after_metrics["reliability_bins"],
            before_ece=before_metrics["ece"],
            after_ece=after_metrics["ece"],
            temperature=learned_temp,
            output_path=out_dir / "reliability_diagram.png",
        )
        artifacts["threshold_curve_png"] = save_threshold_curve_plot(
            sweep_rows=threshold_opt["sweep"],
            recommended_threshold=recommended_thr,
            max_fpr=cal_cfg.max_fpr,
            alert_class=alert_class,
            output_path=out_dir / "threshold_curve.png",
        )

        saved_ckpt_path: Path | None = None
        if output_checkpoint_path is not None:
            saved_ckpt_path = self._save_calibrated_checkpoint(
                target_path=Path(output_checkpoint_path),
                calibration_block=calibration_block,
            )
            artifacts["calibrated_checkpoint"] = saved_ckpt_path

        logger.info(
            "Calibration [%s] complete: T=%.4f | NLL %.4f -> %.4f | ECE %.4f -> %.4f | "
            "recommended threshold (%s, max_fpr=%.2f)=%.2f (FPR=%.4f, F1=%.4f)",
            cal_cfg.split,
            learned_temp,
            before_metrics["nll"],
            after_metrics["nll"],
            before_metrics["ece"],
            after_metrics["ece"],
            alert_class,
            cal_cfg.max_fpr,
            recommended_thr,
            threshold_opt["at_recommended_threshold"]["fpr"],
            threshold_opt["at_recommended_threshold"]["f1_score"],
        )

        return CalibrationResult(
            split=cal_cfg.split,
            temperature=learned_temp,
            recommended_threshold=recommended_thr,
            alert_class=alert_class,
            before_metrics=before_metrics,
            after_metrics=after_metrics,
            threshold_optimization=threshold_opt,
            output_dir=out_dir,
            calibrated_checkpoint_path=saved_ckpt_path,
            artifact_paths=artifacts,
        )

    def _save_calibrated_checkpoint(
        self,
        target_path: Path,
        calibration_block: dict[str, Any],
    ) -> Path:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        updated_ckpt = dict(self.bundle.checkpoint)
        updated_ckpt["calibration"] = calibration_block

        fd, tmp_name = tempfile.mkstemp(dir=str(target_path.parent), suffix=".tmp.pth")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(updated_ckpt, tmp_path)
            os.replace(tmp_path, target_path)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise CalibrationError(f"Failed writing calibrated checkpoint '{target_path}': {exc}") from exc
        return target_path
