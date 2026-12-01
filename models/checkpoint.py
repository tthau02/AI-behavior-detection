"""Atomic checkpoint persistence and strictly-offline model loading for inference/resume."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from core.constants import CHECKPOINT_SCHEMA_VERSION
from core.exceptions import CheckpointError
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from models.base import BaseVideoModel
from models.factory import ModelFactory

# Ensure all built-in Phase 1 & Phase 2 models are registered whenever checkpoint utilities are imported
import models.r3d18  # noqa: F401
import models.slowfast  # noqa: F401
import models.torchvision_video  # noqa: F401
import models.videomae  # noqa: F401
import models.x3d  # noqa: F401


@dataclass
class LoadedModelBundle:
    """Self-contained offline model bundle reconstructed purely from a local checkpoint."""

    model: BaseVideoModel
    class_mapping: ClassMapping
    preprocessor: VideoPreprocessor
    checkpoint: dict[str, Any]
    checkpoint_path: Path

    @property
    def calibration(self) -> dict[str, Any]:
        cal = self.checkpoint.get("calibration")
        return dict(cal) if isinstance(cal, dict) else {}

    @property
    def temperature(self) -> float:
        raw = self.calibration.get("temperature", 1.0)
        try:
            val = float(raw)
            return val if val > 0 else 1.0
        except (TypeError, ValueError):
            return 1.0

    @property
    def recommended_confidence_threshold(self) -> float | None:
        raw = self.calibration.get("recommended_confidence_threshold")
        if raw is None:
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None


def save_checkpoint(
    path: str | Path,
    model: BaseVideoModel,
    class_mapping: ClassMapping,
    preprocessing_metadata: dict[str, Any],
    config_dict: dict[str, Any],
    epoch: int,
    best_metric: float,
    best_metric_name: str = "macro_f1",
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: torch.amp.GradScaler | None = None,
    rng_states: dict[str, Any] | None = None,
    early_stopping_state: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a complete training/inference checkpoint atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_SCHEMA_VERSION,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "model_architecture": model.architecture_name,
        "model_version": model.model_version,
        "model_kwargs": model.get_model_kwargs(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "best_metric_name": str(best_metric_name),
        "early_stopping_state": early_stopping_state,
        "class_mapping": class_mapping.to_dict(),
        "config": config_dict,
        "preprocessing": preprocessing_metadata,
        "rng_states": rng_states,
        "history": list(history) if history is not None else [],
        "metadata": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            **(extra_metadata or {}),
        },
    }

    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp.pth")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise CheckpointError(f"Failed to save checkpoint to '{target}': {exc}") from exc
    return target


def load_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load and validate a local checkpoint file."""
    path = Path(checkpoint_path)
    if not path.exists() or not path.is_file():
        raise CheckpointError(
            f"Checkpoint file not found: '{path}'. "
            "Train a model first or provide a valid --weights path."
        )

    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise CheckpointError(f"Failed to load checkpoint '{path}': {exc}") from exc

    if not isinstance(ckpt, dict):
        raise CheckpointError(f"Invalid checkpoint format in '{path}': expected dict.")

    required_keys = ("model_state_dict", "model_architecture", "class_mapping", "preprocessing")
    missing = [k for k in required_keys if k not in ckpt]
    if missing:
        raise CheckpointError(
            f"Checkpoint '{path}' is missing required key(s): {missing}."
        )
    return ckpt


def load_model_for_inference(
    checkpoint_path: str | Path,
    device: torch.device,
) -> LoadedModelBundle:
    """Reconstruct model, class mapping, and preprocessing strictly OFFLINE from checkpoint.

    Guarantees pretrained=False during instantiation so Kinetics-400 weights are
    NEVER fetched from the Internet during inference or evaluation.
    """
    path = Path(checkpoint_path)
    ckpt = load_checkpoint(path, map_location="cpu")

    class_mapping = ClassMapping.from_dict(ckpt["class_mapping"])
    architecture = str(ckpt["model_architecture"])
    model_version = str(ckpt.get("model_version", "1.0.0"))
    model_kwargs = dict(ckpt.get("model_kwargs") or {})

    model = ModelFactory.create(
        architecture=architecture,
        num_classes=class_mapping.num_classes,
        pretrained=False,
        model_version=model_version,
        **model_kwargs,
    )
    try:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    except Exception as exc:
        raise CheckpointError(
            f"Failed loading weights from '{path}' into '{architecture}': {exc}"
        ) from exc

    model.to(device)
    model.eval()

    preprocessor = VideoPreprocessor.from_metadata(ckpt["preprocessing"], is_train=False)
    return LoadedModelBundle(
        model=model,
        class_mapping=class_mapping,
        preprocessor=preprocessor,
        checkpoint=ckpt,
        checkpoint_path=path,
    )


def export_inference_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
    fp16: bool = False,
) -> dict[str, Any]:
    """Create a slim inference-only .pth by stripping optimizer, scheduler, scaler, and RNG states.

    Reduces R3D-18 checkpoint size from ~398 MB (with AdamW moments) down to ~133 MB (FP32)
    or ~66 MB (FP16) with zero loss of inference metadata.
    """
    src = Path(checkpoint_path)
    dst = Path(output_path)
    ckpt = load_checkpoint(src, map_location="cpu")

    state_dict = ckpt["model_state_dict"]
    if fp16:
        slim_weights = {
            k: (v.half() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in state_dict.items()
        }
    else:
        slim_weights = state_dict

    slim_payload: dict[str, Any] = {
        "checkpoint_version": ckpt.get("checkpoint_version", CHECKPOINT_SCHEMA_VERSION),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "inference_only": True,
        "weights_dtype": "float16" if fp16 else "float32",
        "model_architecture": ckpt["model_architecture"],
        "model_version": ckpt.get("model_version", "1.0.0"),
        "model_kwargs": ckpt.get("model_kwargs") or {},
        "model_state_dict": slim_weights,
        "epoch": int(ckpt.get("epoch", 0)),
        "best_metric": float(ckpt.get("best_metric", 0.0)),
        "best_metric_name": str(ckpt.get("best_metric_name", "macro_f1")),
        "class_mapping": ckpt["class_mapping"],
        "preprocessing": ckpt["preprocessing"],
        "calibration": ckpt.get("calibration") or {},
        "config": ckpt.get("config") or {},
        "metadata": {
            **(ckpt.get("metadata") or {}),
            "stripped_training_state": True,
            "source_checkpoint": str(src.resolve()),
        },
    }

    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), suffix=".tmp.pth")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(slim_payload, tmp_path)
        os.replace(tmp_path, dst)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise CheckpointError(f"Failed saving slim inference checkpoint '{dst}': {exc}") from exc

    src_mb = round(src.stat().st_size / (1024.0 * 1024.0), 2)
    dst_mb = round(dst.stat().st_size / (1024.0 * 1024.0), 2)
    return {
        "source_path": str(src.resolve()),
        "output_path": str(dst.resolve()),
        "weights_dtype": "float16" if fp16 else "float32",
        "source_size_mb": src_mb,
        "output_size_mb": dst_mb,
        "compression_ratio": round(src_mb / max(0.01, dst_mb), 2),
    }
