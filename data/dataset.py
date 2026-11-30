"""Lazy PyTorch Video Dataset and Windows-safe DataLoader builders."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from core.config import AppConfig, AugmentationConfig, PreprocessingConfig
from core.exceptions import CorruptedVideoError, DatasetError
from core.logging import get_logger
from core.seed import make_worker_init_fn
from data.manifest import DatasetManifest, VideoRecord
from data.transforms import VideoPreprocessor, build_video_transform
from data.video_io import read_video_clip

logger = get_logger(__name__)


class VideoBehaviorDataset(Dataset[tuple[torch.Tensor, int]]):
    """Memory-efficient lazy video clip dataset backed by DatasetManifest records.

    Videos are NEVER preloaded into RAM; each __getitem__ decodes only the
    sampled frames of one clip on demand.
    """

    def __init__(
        self,
        records: Sequence[VideoRecord],
        preprocessing: PreprocessingConfig,
        augmentation: AugmentationConfig | None = None,
        is_train: bool = False,
        skip_corrupted_on_load: bool = True,
        max_retry_corrupted: int = 5,
    ) -> None:
        self.records = list(records)
        self.preprocessing = preprocessing
        self.augmentation = augmentation or AugmentationConfig(enabled=False)
        self.is_train = bool(is_train)
        self.skip_corrupted_on_load = bool(skip_corrupted_on_load)
        self.max_retry_corrupted = max(1, int(max_retry_corrupted))
        self.preprocessor: VideoPreprocessor = build_video_transform(
            preprocessing=self.preprocessing,
            augmentation=self.augmentation,
            is_train=self.is_train,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if not self.records:
            raise DatasetError("Cannot index into an empty VideoBehaviorDataset.")

        attempts = 0
        current_idx = index % len(self.records)
        last_error: Exception | None = None

        while attempts < self.max_retry_corrupted:
            rec = self.records[current_idx]
            try:
                clip = read_video_clip(
                    video_path=rec.absolute_path,
                    num_frames=self.preprocessing.num_frames,
                    clip_duration_sec=self.preprocessing.clip_duration_sec,
                    pad_mode=self.preprocessing.pad_mode,
                    temporal_jitter=bool(self.is_train and self.augmentation.enabled and self.augmentation.temporal_jitter),
                )
                tensor = self.preprocessor(clip)
                return tensor, int(rec.class_index)
            except CorruptedVideoError as exc:
                last_error = exc
                logger.warning(
                    "Runtime corrupted video encountered at index %d ('%s'): %s",
                    current_idx,
                    rec.relative_path,
                    exc,
                )
                if not self.skip_corrupted_on_load:
                    raise
                attempts += 1
                current_idx = (current_idx + 1) % len(self.records)

        raise CorruptedVideoError(
            f"Exceeded max_retry_corrupted={self.max_retry_corrupted} starting from index {index}. "
            f"Last error: {last_error}"
        )

    def compute_class_weights(self, num_classes: int) -> torch.Tensor:
        """Compute inverse-frequency balanced class weights for CrossEntropyLoss."""
        counts = Counter(r.class_index for r in self.records)
        total = max(1, len(self.records))
        weights = np.ones(num_classes, dtype=np.float32)
        for idx in range(num_classes):
            c = counts.get(idx, 0)
            weights[idx] = (total / (num_classes * c)) if c > 0 else 1.0
        # Normalize so mean weight == 1.0
        mean_w = float(weights.mean())
        if mean_w > 0:
            weights /= mean_w
        return torch.from_numpy(weights)


def create_dataloader(
    records: Sequence[VideoRecord],
    config: AppConfig,
    is_train: bool,
    batch_size: int | None = None,
    num_workers: int | None = None,
    device_type: str = "cuda",
) -> DataLoader[tuple[torch.Tensor, int]]:
    """Build a Windows-friendly, reproducible DataLoader for a split."""
    dataset = VideoBehaviorDataset(
        records=records,
        preprocessing=config.preprocessing,
        augmentation=config.augmentation if is_train else AugmentationConfig(enabled=False),
        is_train=is_train,
        skip_corrupted_on_load=config.dataset.skip_corrupted_on_load,
    )
    resolved_bs = batch_size if batch_size is not None else (
        config.training.batch_size if is_train else config.evaluation.batch_size
    )
    resolved_workers = num_workers if num_workers is not None else (
        config.training.num_workers if is_train else config.evaluation.num_workers
    )
    pin_memory = bool(config.training.pin_memory and device_type == "cuda")
    persistent = bool(config.training.persistent_workers and resolved_workers > 0)

    generator = torch.Generator()
    generator.manual_seed(config.training.seed + (0 if is_train else 1000))

    return DataLoader(
        dataset,
        batch_size=resolved_bs,
        shuffle=is_train,
        num_workers=resolved_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        drop_last=False,
        worker_init_fn=make_worker_init_fn(config.training.seed) if resolved_workers > 0 else None,
        generator=generator if is_train else None,
    )


def create_split_dataloaders(
    manifest: DatasetManifest,
    config: AppConfig,
    device_type: str = "cuda",
    batch_size_override: int | None = None,
    num_workers_override: int | None = None,
) -> dict[str, DataLoader[tuple[torch.Tensor, int]]]:
    """Create train, val, and (when non-empty) test DataLoaders from a manifest."""
    loaders: dict[str, DataLoader[tuple[torch.Tensor, int]]] = {}
    for split in ("train", "val", "test"):
        split_records = manifest.get_split_records(split)
        if not split_records:
            continue
        loaders[split] = create_dataloader(
            records=split_records,
            config=config,
            is_train=(split == "train"),
            batch_size=batch_size_override,
            num_workers=num_workers_override,
            device_type=device_type,
        )
    return loaders
