"""Complete PyTorch CUDA Training Engine optimized for NVIDIA RTX 3070 (8GB VRAM)."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.config import AppConfig
from core.device import (
    amp_autocast,
    collect_device_info,
    configure_cpu_threads,
    create_grad_scaler,
    get_vram_stats,
    reset_peak_vram,
    resolve_device,
)
from core.exceptions import CUDAOutOfMemoryError, TrainingError
from core.logging import get_logger
from core.seed import capture_rng_states, restore_rng_states, seed_everything
from data.dataset import VideoBehaviorDataset, create_dataloader
from data.manifest import DatasetManifest
from models.base import BaseVideoModel
from models.checkpoint import load_checkpoint, save_checkpoint
from models.factory import ModelFactory
from training.callbacks import EarlyStopping, MetricsLogger, TrainingStatusTracker
from utils.metrics import compute_classification_metrics
from utils.visualization import save_training_charts

logger = get_logger(__name__)


@dataclass
class TrainingSummary:
    """Result summary returned after a real training run."""

    epochs_completed: int
    total_train_batches: int
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    best_checkpoint_path: Path | None
    latest_checkpoint_path: Path | None
    interrupted: bool
    early_stopped: bool
    device: str
    final_batch_size: int
    peak_vram_mb: float
    history: list[dict[str, Any]]


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


class TrainingEngine:
    """Production training engine with AMP FP16, exact gradient accumulation, OOM safety, and resume."""

    def __init__(
        self,
        config: AppConfig,
        manifest: DatasetManifest,
        is_synthetic_run: bool = False,
    ) -> None:
        self.config = config
        self.manifest = manifest
        self.is_synthetic_run = bool(is_synthetic_run)
        self.device = resolve_device(config.training.device)

        self.checkpoints_dir = Path(config.paths.checkpoints_dir)
        self.best_ckpt_path = self.checkpoints_dir / "best" / "best_model.pth"
        self.latest_ckpt_path = self.checkpoints_dir / "latest" / "latest_model.pth"
        self.epochs_ckpt_dir = self.checkpoints_dir / "epochs"

    def _build_optimizer(self, model: BaseVideoModel) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise TrainingError("Model has 0 trainable parameters; check freeze_backbone settings.")

        opt_name = self.config.training.optimizer.lower()
        lr = self.config.training.learning_rate
        wd = self.config.training.weight_decay

        if opt_name == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        if opt_name == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=wd)
        if opt_name == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
        raise TrainingError(f"Unsupported optimizer '{self.config.training.optimizer}'.")

    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> Any | None:
        sched_name = self.config.training.scheduler.lower()
        epochs = self.config.training.epochs
        warmup = min(self.config.training.warmup_epochs, max(0, epochs - 1))
        min_lr_ratio = self.config.training.min_lr / max(1e-12, self.config.training.learning_rate)

        if sched_name == "none":
            return None
        if sched_name == "cosine":
            def lr_lambda(current_epoch: int) -> float:
                if warmup > 0 and current_epoch < warmup:
                    return float(current_epoch + 1) / float(warmup)
                denom = max(1, epochs - warmup)
                progress = min(1.0, float(current_epoch - warmup) / float(denom))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        if sched_name == "step":
            step_size = max(1, epochs // 3)
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)
        if sched_name == "reduce_on_plateau":
            mode = "min" if self.config.training.best_metric == "val_loss" else "max"
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode=mode, factor=0.5, patience=max(1, self.config.training.early_stopping_patience // 2)
            )
        raise TrainingError(f"Unsupported scheduler '{self.config.training.scheduler}'.")

    def _build_criterion(self, train_dataset: VideoBehaviorDataset) -> nn.Module:
        weight: torch.Tensor | None = None
        if self.config.training.use_class_weights:
            weight = train_dataset.compute_class_weights(self.manifest.class_mapping.num_classes).to(
                self.device
            )
            logger.info("Using class-weighted CrossEntropyLoss: %s", weight.detach().cpu().tolist())
        return nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=float(self.config.training.label_smoothing),
        )

    def _run_train_epoch(
        self,
        model: BaseVideoModel,
        loader: DataLoader[tuple[torch.Tensor, int]],
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        epoch: int,
        total_epochs: int,
        max_batches: int = 0,
        status_tracker: TrainingStatusTracker | None = None,
    ) -> tuple[float, float, int]:
        """Execute one training epoch with mathematically exact gradient accumulation."""
        model.train()
        optimizer.zero_grad(set_to_none=True)

        grad_accum = max(1, int(self.config.training.grad_accum_steps))
        total_steps = len(loader) if max_batches <= 0 else min(len(loader), max_batches)
        if total_steps == 0:
            raise TrainingError("Training DataLoader yielded 0 batches.")

        non_blocking = self.device.type == "cuda"
        running_loss = 0.0
        correct = 0
        total_samples = 0
        batches_processed = 0

        pbar = tqdm(
            enumerate(loader),
            total=total_steps,
            desc=f"Epoch {epoch}/{total_epochs} [Train]",
            leave=False,
            dynamic_ncols=True,
        )
        for step_idx, (clips, labels) in pbar:
            if max_batches > 0 and step_idx >= max_batches:
                break

            clips = clips.to(self.device, non_blocking=non_blocking)
            labels = labels.to(self.device, dtype=torch.long, non_blocking=non_blocking)

            # Exact accumulation denominator, including shorter final accumulation window
            window_start = (step_idx // grad_accum) * grad_accum
            window_size = min(grad_accum, total_steps - window_start)

            with amp_autocast(
                device=self.device,
                enabled=self.config.training.amp_enabled,
                dtype_name=self.config.training.amp_dtype,
            ):
                logits = model(clips)
                raw_loss = criterion(logits, labels)
                scaled_loss = raw_loss / float(window_size)

            scaler.scale(scaled_loss).backward()

            is_step_boundary = ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == total_steps)
            if is_step_boundary:
                if self.config.training.grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=float(self.config.training.grad_clip_norm),
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            batch_n = int(labels.size(0))
            loss_val = float(raw_loss.detach().item())
            preds = logits.detach().argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total_samples += batch_n
            running_loss += loss_val * batch_n
            batches_processed += 1

            pbar.set_postfix(
                loss=f"{running_loss / max(1, total_samples):.4f}",
                acc=f"{correct / max(1, total_samples):.3f}",
            )
            if status_tracker is not None:
                status_tracker.update(
                    force=(step_idx == 0 or (step_idx + 1) == total_steps),
                    status="running",
                    phase="train",
                    current_epoch=epoch,
                    total_epochs=total_epochs,
                    current_batch=step_idx + 1,
                    total_batches=total_steps,
                    live_train_loss=round(running_loss / max(1, total_samples), 6),
                    live_train_accuracy=round(correct / max(1, total_samples), 6),
                )

        pbar.close()
        avg_loss = running_loss / max(1, total_samples)
        accuracy = correct / max(1, total_samples)
        return avg_loss, accuracy, batches_processed

    def _run_val_epoch(
        self,
        model: BaseVideoModel,
        loader: DataLoader[tuple[torch.Tensor, int]],
        criterion: nn.Module,
        epoch: int,
        total_epochs: int,
        max_batches: int = 0,
        status_tracker: TrainingStatusTracker | None = None,
    ) -> dict[str, Any]:
        """Run validation strictly inside torch.inference_mode() without gradient graph."""
        model.eval()
        total_steps = len(loader) if max_batches <= 0 else min(len(loader), max_batches)
        if total_steps == 0:
            raise TrainingError("Validation DataLoader yielded 0 batches.")

        non_blocking = self.device.type == "cuda"
        running_loss = 0.0
        total_samples = 0
        all_targets: list[int] = []
        all_preds: list[int] = []
        all_probs: list[np.ndarray] = []

        pbar = tqdm(
            enumerate(loader),
            total=total_steps,
            desc=f"Epoch {epoch}/{total_epochs} [Val]  ",
            leave=False,
            dynamic_ncols=True,
        )
        with torch.inference_mode():
            for step_idx, (clips, labels) in pbar:
                if max_batches > 0 and step_idx >= max_batches:
                    break
                clips = clips.to(self.device, non_blocking=non_blocking)
                labels = labels.to(self.device, dtype=torch.long, non_blocking=non_blocking)

                with amp_autocast(
                    device=self.device,
                    enabled=self.config.training.amp_enabled,
                    dtype_name=self.config.training.amp_dtype,
                ):
                    logits = model(clips)
                    loss = criterion(logits, labels)
                    probs = torch.softmax(logits.float(), dim=1)

                batch_n = int(labels.size(0))
                running_loss += float(loss.item()) * batch_n
                total_samples += batch_n

                preds = probs.argmax(dim=1)
                all_targets.extend(labels.cpu().tolist())
                all_preds.extend(preds.cpu().tolist())
                all_probs.append(probs.cpu().numpy())
                if status_tracker is not None:
                    status_tracker.update(
                        force=(step_idx == 0 or (step_idx + 1) == total_steps),
                        status="running",
                        phase="val",
                        current_epoch=epoch,
                        total_epochs=total_epochs,
                        current_batch=step_idx + 1,
                        total_batches=total_steps,
                    )

        pbar.close()
        probs_np = np.concatenate(all_probs, axis=0) if all_probs else None
        metrics = compute_classification_metrics(
            y_true=all_targets,
            y_pred=all_preds,
            class_names=self.manifest.class_mapping.classes,
            y_probs=probs_np,
            alert_class=self.config.evaluation.alert_class,
        )
        metrics["val_loss"] = running_loss / max(1, total_samples)
        return metrics

    def _log_device_banner(self, batch_size: int) -> None:
        info = collect_device_info(self.config.training.device)
        logger.info("=== Training Environment ===")
        logger.info("Device: %s | PyTorch: %s | CUDA build: %s", self.device, info.torch_version, info.cuda_version)
        if info.gpu_name:
            logger.info(
                "GPU: %s (CC %s) | Total VRAM: %.1f MB | Batch size: %d | Grad accum: %d (effective BS=%d) | AMP: %s (%s)",
                info.gpu_name,
                info.compute_capability,
                info.total_vram_mb or 0.0,
                batch_size,
                self.config.training.grad_accum_steps,
                batch_size * self.config.training.grad_accum_steps,
                self.config.training.amp_enabled,
                self.config.training.amp_dtype,
            )
        else:
            logger.info(
                "Running on CPU | Batch size: %d | Grad accum: %d",
                batch_size,
                self.config.training.grad_accum_steps,
            )

    def fit(
        self,
        resume_path: str | Path | None = None,
        smoke_test_batches: int | None = None,
        init_weights_path: str | Path | None = None,
    ) -> TrainingSummary:
        """Train model end-to-end with optional resume/weight-init and CUDA OOM retry support."""
        train_records = self.manifest.get_split_records("train")
        val_records = self.manifest.get_split_records("val")
        if not train_records:
            raise TrainingError(
                "Training split has 0 samples. Prepare a dataset with videos in datasets/raw/<class>/ first."
            )
        if not val_records:
            raise TrainingError(
                "Validation split has 0 samples. Ensure each class has enough videos/groups for train/val/test."
            )

        effective_smoke_batches = (
            smoke_test_batches
            if smoke_test_batches is not None
            else int(self.config.training.smoke_test_batches)
        )

        # Build candidate batch size list for optional OOM retry
        candidate_batch_sizes = [int(self.config.training.batch_size)]
        if self.config.training.auto_retry_on_oom:
            for bs in self.config.training.oom_fallback_batch_sizes:
                if int(bs) < candidate_batch_sizes[-1] and int(bs) >= 1:
                    candidate_batch_sizes.append(int(bs))

        active_resume = Path(resume_path) if resume_path is not None else None
        init_weights = Path(init_weights_path) if init_weights_path is not None else None
        for attempt_idx, batch_size in enumerate(candidate_batch_sizes):
            try:
                return self._fit_with_batch_size(
                    train_records=train_records,
                    val_records=val_records,
                    batch_size=batch_size,
                    resume_path=active_resume,
                    smoke_test_batches=effective_smoke_batches,
                    init_weights_path=init_weights,
                )
            except CUDAOutOfMemoryError as oom_exc:
                if attempt_idx + 1 < len(candidate_batch_sizes):
                    next_bs = candidate_batch_sizes[attempt_idx + 1]
                    logger.warning(
                        "CUDA Out of Memory at batch_size=%d. Retrying cleanly with batch_size=%d...",
                        batch_size,
                        next_bs,
                    )
                    gc.collect()
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    # Resume cleanly from last completed epoch checkpoint if one exists
                    if self.latest_ckpt_path.exists():
                        active_resume = self.latest_ckpt_path
                    continue
                raise oom_exc

        raise TrainingError("Training failed across all configured batch sizes.")

    def _fit_with_batch_size(
        self,
        train_records: list[Any],
        val_records: list[Any],
        batch_size: int,
        resume_path: Path | None,
        smoke_test_batches: int,
        init_weights_path: Path | None = None,
    ) -> TrainingSummary:
        seed_everything(self.config.training.seed, deterministic=self.config.training.deterministic)
        if self.device.type == "cpu":
            configure_cpu_threads(self.config.service.cpu_threads)
        self._log_device_banner(batch_size)

        train_loader = create_dataloader(
            records=train_records,
            config=self.config,
            is_train=True,
            batch_size=batch_size,
            device_type=self.device.type,
        )
        val_loader = create_dataloader(
            records=val_records,
            config=self.config,
            is_train=False,
            batch_size=batch_size,
            device_type=self.device.type,
        )

        # When resuming from or initializing from a local checkpoint, never force pretrained download
        resume_ckpt: dict[str, Any] | None = None
        init_ckpt: dict[str, Any] | None = None
        if resume_path is not None:
            resume_ckpt = load_checkpoint(resume_path, map_location="cpu")
            saved_classes = resume_ckpt["class_mapping"]["classes"]
            if saved_classes != self.manifest.class_mapping.classes:
                raise TrainingError(
                    f"Checkpoint class mapping {saved_classes} does not match manifest classes "
                    f"{self.manifest.class_mapping.classes}."
                )
        elif init_weights_path is not None:
            init_ckpt = load_checkpoint(init_weights_path, map_location="cpu")
            saved_classes = init_ckpt["class_mapping"]["classes"]
            if saved_classes != self.manifest.class_mapping.classes:
                raise TrainingError(
                    f"Init weights class mapping {saved_classes} does not match manifest classes "
                    f"{self.manifest.class_mapping.classes}."
                )

        model = ModelFactory.create_from_config(
            model_config=self.config.model,
            num_classes=self.manifest.class_mapping.num_classes,
            force_no_pretrained=(resume_ckpt is not None or init_ckpt is not None),
        )
        if resume_ckpt is not None:
            model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)
        elif init_ckpt is not None:
            model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
            logger.info("Initialized model weights from '%s' for fresh fine-tuning.", init_weights_path)
        model.to(self.device)

        param_stats = model.parameter_summary()
        logger.info(
            "Model '%s' (v%s) | Classes: %s | Params: total=%d, trainable=%d, frozen=%d",
            model.architecture_name,
            model.model_version,
            self.manifest.class_mapping.classes,
            param_stats["total_params"],
            param_stats["trainable_params"],
            param_stats["frozen_params"],
        )

        assert isinstance(train_loader.dataset, VideoBehaviorDataset)
        criterion = self._build_criterion(train_loader.dataset)
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer)
        scaler = create_grad_scaler(
            device=self.device,
            enabled=self.config.training.amp_enabled,
            dtype_name=self.config.training.amp_dtype,
        )

        best_metric_name = self.config.training.best_metric
        monitor_mode = "min" if best_metric_name == "val_loss" else "max"
        early_stopping = EarlyStopping(
            patience=self.config.training.early_stopping_patience,
            mode=monitor_mode,
        )

        start_epoch = 1
        best_metric_val = float("inf") if monitor_mode == "min" else float("-inf")
        best_epoch = 0
        initial_history: list[dict[str, Any]] = []

        if resume_ckpt is not None:
            if resume_ckpt.get("optimizer_state_dict") is not None:
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if scheduler is not None and resume_ckpt.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            if resume_ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            early_stopping.load_state_dict(resume_ckpt.get("early_stopping_state"))
            start_epoch = int(resume_ckpt["epoch"]) + 1
            best_metric_val = float(resume_ckpt.get("best_metric", best_metric_val))
            initial_history = list(resume_ckpt.get("history") or [])
            if initial_history:
                best_row = (
                    min(initial_history, key=lambda r: float(r.get("val_loss", float("inf"))))
                    if monitor_mode == "min"
                    else max(initial_history, key=lambda r: float(r.get("val_macro_f1", -1.0)))
                )
                best_epoch = int(best_row["epoch"])
            restore_rng_states(resume_ckpt.get("rng_states"))
            logger.info(
                "Resumed training from '%s' at epoch %d (best %s=%.4f).",
                resume_path,
                start_epoch,
                best_metric_name,
                best_metric_val,
            )

        preprocessing_meta = train_loader.dataset.preprocessor.to_metadata()
        metrics_logger = MetricsLogger(
            logs_dir=self.config.paths.logs_dir,
            tensorboard_dir=self.config.paths.tensorboard_dir,
            tensorboard_enabled=self.config.logging.tensorboard_enabled,
            initial_history=initial_history,
        )
        status_tracker = TrainingStatusTracker(logs_dir=self.config.paths.logs_dir)
        run_start_wall = time.perf_counter()
        dev_info = collect_device_info(self.config.training.device)

        total_epochs = int(self.config.training.epochs)
        total_train_batches = 0
        epochs_completed = max(0, start_epoch - 1)
        interrupted = False
        early_stopped = False
        overall_peak_vram = 0.0
        best_saved: Path | None = self.best_ckpt_path if self.best_ckpt_path.exists() else None
        latest_saved: Path | None = self.latest_ckpt_path if self.latest_ckpt_path.exists() else None

        status_tracker.update(
            force=True,
            status="running",
            phase="initializing",
            architecture=model.architecture_name,
            classes=list(self.manifest.class_mapping.classes),
            device=str(self.device),
            gpu_name=dev_info.gpu_name,
            total_vram_mb=dev_info.total_vram_mb or 0.0,
            batch_size=batch_size,
            grad_accum_steps=int(self.config.training.grad_accum_steps),
            amp_enabled=bool(self.config.training.amp_enabled and self.device.type == "cuda"),
            current_epoch=start_epoch,
            epochs_completed=epochs_completed,
            total_epochs=total_epochs,
            current_batch=0,
            total_batches=len(train_loader) if smoke_test_batches <= 0 else min(len(train_loader), smoke_test_batches),
            best_epoch=best_epoch,
            best_metric_name=best_metric_name,
            best_metric_value=None if not np.isfinite(best_metric_val) else round(float(best_metric_val), 6),
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            gpu_allocated_mb=0.0,
            gpu_reserved_mb=0.0,
            gpu_peak_allocated_mb=0.0,
            elapsed_sec=0.0,
            is_synthetic_smoke_test=self.is_synthetic_run,
            error_message=None,
        )

        extra_meta = {
            "is_synthetic_smoke_test": self.is_synthetic_run,
            "smoke_test_batches": smoke_test_batches,
            "batch_size_used": batch_size,
        }

        try:
            for epoch in range(start_epoch, total_epochs + 1):
                epoch_start = time.perf_counter()
                reset_peak_vram(self.device)

                try:
                    train_loss, train_acc, batch_count = self._run_train_epoch(
                        model=model,
                        loader=train_loader,
                        criterion=criterion,
                        optimizer=optimizer,
                        scaler=scaler,
                        epoch=epoch,
                        total_epochs=total_epochs,
                        max_batches=smoke_test_batches,
                        status_tracker=status_tracker,
                    )
                    total_train_batches += batch_count

                    val_metrics = self._run_val_epoch(
                        model=model,
                        loader=val_loader,
                        criterion=criterion,
                        epoch=epoch,
                        total_epochs=total_epochs,
                        max_batches=smoke_test_batches,
                        status_tracker=status_tracker,
                    )
                except BaseException as exc:
                    if _is_cuda_oom(exc):
                        vram = get_vram_stats(self.device)
                        suggestion = (
                            f"CUDA Out of Memory during epoch {epoch} with batch_size={batch_size} "
                            f"(allocated={vram['allocated_mb']} MB, reserved={vram['reserved_mb']} MB, "
                            f"peak={vram['peak_allocated_mb']} MB / total={vram['total_mb']} MB). "
                            "Hay giam training.batch_size xuong 2 hoac 1 (va tang grad_accum_steps tuong ung) "
                            "hoac bat training.auto_retry_on_oom=true."
                        )
                        status_tracker.update(force=True, status="failed", error_message=suggestion)
                        logger.error(suggestion)
                        raise CUDAOutOfMemoryError(suggestion) from exc
                    if not isinstance(exc, KeyboardInterrupt):
                        status_tracker.update(force=True, status="failed", error_message=str(exc))
                    raise

                current_lr = float(optimizer.param_groups[0]["lr"])
                if scheduler is not None:
                    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        monitored_for_sched = (
                            val_metrics["val_loss"]
                            if best_metric_name == "val_loss"
                            else val_metrics["macro_f1"]
                        )
                        scheduler.step(monitored_for_sched)
                    else:
                        scheduler.step()

                vram = get_vram_stats(self.device)
                overall_peak_vram = max(overall_peak_vram, vram["peak_allocated_mb"])
                elapsed_sec = time.perf_counter() - epoch_start

                monitored_value = (
                    float(val_metrics["val_loss"])
                    if best_metric_name == "val_loss"
                    else float(val_metrics["macro_f1"])
                )
                is_best = early_stopping.step(monitored_value)
                if is_best:
                    best_metric_val = monitored_value
                    best_epoch = epoch

                epoch_row = {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "train_accuracy": round(train_acc, 6),
                    "val_loss": round(float(val_metrics["val_loss"]), 6),
                    "val_accuracy": round(float(val_metrics["accuracy"]), 6),
                    "val_macro_precision": round(float(val_metrics["macro_precision"]), 6),
                    "val_macro_recall": round(float(val_metrics["macro_recall"]), 6),
                    "val_macro_f1": round(float(val_metrics["macro_f1"]), 6),
                    "val_weighted_f1": round(float(val_metrics["weighted_f1"]), 6),
                    "learning_rate": current_lr,
                    "gpu_allocated_mb": vram["allocated_mb"],
                    "gpu_reserved_mb": vram["reserved_mb"],
                    "gpu_peak_allocated_mb": vram["peak_allocated_mb"],
                    "epoch_time_sec": round(elapsed_sec, 3),
                    "is_best": is_best,
                }
                metrics_logger.log_epoch(epoch_row)
                epochs_completed = epoch

                status_tracker.update(
                    force=True,
                    status="running",
                    phase="epoch_done",
                    current_epoch=epoch,
                    epochs_completed=epochs_completed,
                    total_epochs=total_epochs,
                    best_epoch=best_epoch,
                    best_metric_value=round(float(best_metric_val), 6),
                    learning_rate=current_lr,
                    live_train_loss=round(train_loss, 6),
                    live_train_accuracy=round(train_acc, 6),
                    last_val_loss=round(float(val_metrics["val_loss"]), 6),
                    last_val_accuracy=round(float(val_metrics["accuracy"]), 6),
                    last_val_macro_f1=round(float(val_metrics["macro_f1"]), 6),
                    gpu_allocated_mb=vram["allocated_mb"],
                    gpu_reserved_mb=vram["reserved_mb"],
                    gpu_peak_allocated_mb=overall_peak_vram,
                    elapsed_sec=round(time.perf_counter() - run_start_wall, 2),
                )

                logger.info(
                    "Epoch %02d/%02d | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f "
                    "P=%.4f R=%.4f F1=%.4f | lr=%.2e | peak_vram=%.1fMB | %.1fs%s",
                    epoch,
                    total_epochs,
                    train_loss,
                    train_acc,
                    val_metrics["val_loss"],
                    val_metrics["accuracy"],
                    val_metrics["macro_precision"],
                    val_metrics["macro_recall"],
                    val_metrics["macro_f1"],
                    current_lr,
                    vram["peak_allocated_mb"],
                    elapsed_sec,
                    " [BEST]" if is_best else "",
                )

                rng_states = capture_rng_states()
                latest_saved = save_checkpoint(
                    path=self.latest_ckpt_path,
                    model=model,
                    class_mapping=self.manifest.class_mapping,
                    preprocessing_metadata=preprocessing_meta,
                    config_dict=self.config.to_dict(),
                    epoch=epoch,
                    best_metric=best_metric_val,
                    best_metric_name=best_metric_name,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    rng_states=rng_states,
                    early_stopping_state=early_stopping.state_dict(),
                    history=metrics_logger.history,
                    extra_metadata=extra_meta,
                )

                if is_best:
                    best_saved = save_checkpoint(
                        path=self.best_ckpt_path,
                        model=model,
                        class_mapping=self.manifest.class_mapping,
                        preprocessing_metadata=preprocessing_meta,
                        config_dict=self.config.to_dict(),
                        epoch=epoch,
                        best_metric=best_metric_val,
                        best_metric_name=best_metric_name,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        rng_states=rng_states,
                        early_stopping_state=early_stopping.state_dict(),
                        history=metrics_logger.history,
                        extra_metadata=extra_meta,
                    )

                if (
                    self.config.training.save_epoch_checkpoints
                    and epoch % max(1, int(self.config.training.epoch_checkpoint_interval)) == 0
                ):
                    save_checkpoint(
                        path=self.epochs_ckpt_dir / f"epoch_{epoch:03d}.pth",
                        model=model,
                        class_mapping=self.manifest.class_mapping,
                        preprocessing_metadata=preprocessing_meta,
                        config_dict=self.config.to_dict(),
                        epoch=epoch,
                        best_metric=best_metric_val,
                        best_metric_name=best_metric_name,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        rng_states=rng_states,
                        early_stopping_state=early_stopping.state_dict(),
                        history=metrics_logger.history,
                        extra_metadata=extra_meta,
                    )

                if early_stopping.should_stop:
                    early_stopped = True
                    logger.info(
                        "Early stopping triggered after %d epoch(s) without %s improvement.",
                        early_stopping.patience,
                        best_metric_name,
                    )
                    break

        except KeyboardInterrupt:
            interrupted = True
            logger.warning(
                "Training interrupted safely by Ctrl+C at epoch %d. Saving latest state...",
                epochs_completed,
            )
            if epochs_completed > 0:
                latest_saved = save_checkpoint(
                    path=self.latest_ckpt_path,
                    model=model,
                    class_mapping=self.manifest.class_mapping,
                    preprocessing_metadata=preprocessing_meta,
                    config_dict=self.config.to_dict(),
                    epoch=epochs_completed,
                    best_metric=best_metric_val,
                    best_metric_name=best_metric_name,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    rng_states=capture_rng_states(),
                    early_stopping_state=early_stopping.state_dict(),
                    history=metrics_logger.history,
                    extra_metadata={**extra_meta, "interrupted": True},
                )
        finally:
            final_status = (
                "interrupted"
                if interrupted
                else ("early_stopped" if early_stopped else ("completed" if epochs_completed >= total_epochs else status_tracker._state.get("status", "idle")))
            )
            status_tracker.update(
                force=True,
                status=final_status,
                phase="done",
                epochs_completed=epochs_completed,
                best_epoch=best_epoch,
                best_metric_value=None if not np.isfinite(best_metric_val) else round(float(best_metric_val), 6),
                gpu_peak_allocated_mb=overall_peak_vram,
                elapsed_sec=round(time.perf_counter() - run_start_wall, 2),
            )
            if metrics_logger.history:
                save_training_charts(metrics_logger.history, self.config.paths.logs_dir)
            metrics_logger.close()

        return TrainingSummary(
            epochs_completed=epochs_completed,
            total_train_batches=total_train_batches,
            best_epoch=best_epoch,
            best_metric_name=best_metric_name,
            best_metric_value=best_metric_val,
            best_checkpoint_path=best_saved,
            latest_checkpoint_path=latest_saved,
            interrupted=interrupted,
            early_stopped=early_stopped,
            device=str(self.device),
            final_batch_size=batch_size,
            peak_vram_mb=overall_peak_vram,
            history=metrics_logger.history,
        )
