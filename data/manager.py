"""Dataset discovery, validation, deduplication, leakage-safe group splitting, and manifest generation."""

from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import AppConfig
from core.exceptions import DataLeakageError, DatasetError
from core.logging import get_logger
from data.manifest import (
    MANIFEST_SCHEMA_VERSION,
    ClassMapping,
    DatasetManifest,
    VideoRecord,
)
from data.video_io import probe_video
from utils.hashing import compute_file_sha256
from utils.io import load_json

logger = get_logger(__name__)


class DatasetManager:
    """Manage raw video datasets without ever modifying or deleting original videos."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.raw_dir = Path(config.paths.raw_data_dir)
        self.manifests_dir = Path(config.paths.manifests_dir)
        self.extensions = {ext.lower() for ext in config.dataset.supported_extensions}

    def _discover_classes(self) -> ClassMapping:
        if not self.raw_dir.exists():
            raise DatasetError(
                f"Raw dataset directory does not exist: '{self.raw_dir}'. "
                "Create class folders such as datasets/raw/normal and datasets/raw/fighting."
            )

        subdirs = sorted(
            [p.name for p in self.raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        )

        if self.config.dataset.auto_discover_classes:
            if len(subdirs) < 2:
                raise DatasetError(
                    f"auto_discover_classes=True found fewer than 2 class folders in '{self.raw_dir}': {subdirs}"
                )
            return ClassMapping.from_classes(subdirs)

        configured = list(self.config.dataset.classes)
        # Preserve configured class ordering for stable indices across runs
        extra_dirs = [d for d in subdirs if d not in configured]
        if extra_dirs:
            logger.warning(
                "Found additional folder(s) under '%s' not listed in dataset.classes: %s. "
                "Add them to dataset.classes or enable auto_discover_classes to include them.",
                self.raw_dir,
                extra_dirs,
            )
        return ClassMapping.from_classes(configured)

    def _load_external_metadata(self) -> dict[str, str]:
        """Load optional metadata mapping relative_path (or filename) -> source_group_id."""
        meta_path_cfg = self.config.dataset.metadata_file
        candidates: list[Path] = []
        if meta_path_cfg:
            candidates.append(Path(meta_path_cfg))
        else:
            candidates.extend([self.raw_dir / "metadata.csv", self.raw_dir / "metadata.json"])

        mapping: dict[str, str] = {}
        for candidate in candidates:
            if not candidate.exists():
                if meta_path_cfg:
                    raise DatasetError(f"Configured dataset.metadata_file not found: {candidate}")
                continue

            if candidate.suffix.lower() == ".json":
                raw = load_json(candidate)
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        key = str(k).replace("\\", "/").strip()
                        if isinstance(v, dict) and "source_group_id" in v:
                            mapping[key] = str(v["source_group_id"]).strip()
                        elif isinstance(v, str):
                            mapping[key] = v.strip()
                elif isinstance(raw, list):
                    for item in raw:
                        if isinstance(item, dict) and "source_group_id" in item:
                            p_val = item.get("relative_path") or item.get("path") or item.get("filename")
                            if p_val:
                                mapping[str(p_val).replace("\\", "/").strip()] = str(
                                    item["source_group_id"]
                                ).strip()
            elif candidate.suffix.lower() == ".csv":
                with candidate.open("r", encoding="utf-8-sig", newline="") as fh:
                    reader = csv.DictReader(fh)
                    for row in reader:
                        group_val = (row.get("source_group_id") or "").strip()
                        path_val = (
                            row.get("relative_path")
                            or row.get("path")
                            or row.get("filename")
                            or ""
                        ).replace("\\", "/").strip()
                        if path_val and group_val:
                            mapping[path_val] = group_val
            logger.info("Loaded %d source_group_id entries from '%s'.", len(mapping), candidate)
            break

        return mapping

    def _resolve_source_group(
        self,
        relative_path: str,
        file_stem: str,
        video_id: str,
        external_meta: dict[str, str],
        compiled_regex: re.Pattern[str] | None,
    ) -> tuple[str, str]:
        """Resolve (source_group_id, origin) with explicit provenance."""
        rel_norm = relative_path.replace("\\", "/")
        filename = Path(rel_norm).name

        if rel_norm in external_meta:
            return external_meta[rel_norm], "metadata_file"
        if filename in external_meta:
            return external_meta[filename], "metadata_file"

        if compiled_regex is not None:
            match = compiled_regex.match(file_stem)
            if match:
                group_val = (
                    match.group("group")
                    if "group" in match.groupdict()
                    else match.group(1)
                )
                if group_val and group_val.strip():
                    return group_val.strip(), "filename_pattern"

        return f"ungrouped::{video_id}", "fallback_unique"

    def _split_groups_stratified(
        self,
        records: list[VideoRecord],
    ) -> None:
        """Assign train/val/test splits atomically at source_group_id granularity.

        Guarantees:
            1. Every clip sharing a source_group_id is assigned to the exact same split.
            2. Reproducible given config.dataset.seed.
            3. Balances per-class record counts closely toward train/val/test ratios.
        """
        if not records:
            return

        rng = random.Random(self.config.dataset.seed)
        ratios = {
            "train": self.config.dataset.train_ratio,
            "val": self.config.dataset.val_ratio,
            "test": self.config.dataset.test_ratio,
        }
        splits = ("train", "val", "test")

        # Group records by source_group_id
        groups: dict[str, list[VideoRecord]] = defaultdict(list)
        for rec in records:
            groups[rec.source_group_id].append(rec)

        # Compute class totals to set target record counts per (class, split)
        class_totals = Counter(rec.label for rec in records)
        target_counts: dict[str, dict[str, float]] = {
            cls: {sp: class_totals[cls] * ratios[sp] for sp in splits}
            for cls in class_totals
        }
        current_counts: dict[str, dict[str, int]] = {
            cls: {sp: 0 for sp in splits} for cls in class_totals
        }
        split_totals: dict[str, int] = {sp: 0 for sp in splits}
        total_records = len(records)
        target_split_totals = {sp: total_records * ratios[sp] for sp in splits}

        # Deterministic shuffle, then process larger groups first (helps balanced packing)
        group_ids = sorted(groups.keys())
        rng.shuffle(group_ids)
        group_ids.sort(key=lambda gid: len(groups[gid]), reverse=True)

        # Count how many groups contain each class to prioritize ensuring val/test coverage
        for gid in group_ids:
            grp_records = groups[gid]
            grp_class_counts = Counter(r.label for r in grp_records)

            best_split = "train"
            best_score = float("-inf")
            for sp in splits:
                # Score measures how much this split needs the group's classes relative to target
                score = 0.0
                for cls_name, cnt in grp_class_counts.items():
                    target = target_counts[cls_name][sp]
                    current = current_counts[cls_name][sp]
                    if target > 0:
                        deficit = (target - current) / target
                        # Slight bonus if split currently has 0 samples of this class and target >= 0.5
                        zero_bonus = 0.35 if (current == 0 and target >= 0.5) else 0.0
                        score += cnt * (deficit + zero_bonus)
                    else:
                        score -= cnt * 1.0

                # Tie-break using global split deficit
                global_target = max(1e-6, target_split_totals[sp])
                score += 0.1 * ((global_target - split_totals[sp]) / global_target)

                if score > best_score:
                    best_score = score
                    best_split = sp

            for rec in grp_records:
                rec.split = best_split
                current_counts[rec.label][best_split] += 1
                split_totals[best_split] += 1

    def _audit_leakage(self, records: list[VideoRecord]) -> dict[str, Any]:
        """Verify strictly zero source_group_id and content-hash overlap across splits."""
        split_groups: dict[str, set[str]] = defaultdict(set)
        split_hashes: dict[str, set[str]] = defaultdict(set)

        for rec in records:
            split_groups[rec.split].add(rec.source_group_id)
            split_hashes[rec.split].add(rec.sha256)

        group_overlaps: dict[str, list[str]] = {}
        hash_overlaps: dict[str, list[str]] = {}
        pairs = [("train", "val"), ("train", "test"), ("val", "test")]
        for a, b in pairs:
            g_inter = sorted(split_groups[a] & split_groups[b])
            h_inter = sorted(split_hashes[a] & split_hashes[b])
            if g_inter:
                group_overlaps[f"{a}_vs_{b}"] = g_inter
            if h_inter:
                hash_overlaps[f"{a}_vs_{b}"] = h_inter

        passed = not group_overlaps and not hash_overlaps
        audit = {
            "passed": passed,
            "group_overlaps": group_overlaps,
            "hash_overlaps": hash_overlaps,
        }
        if not passed:
            raise DataLeakageError(
                f"Data leakage detected during post-split audit: {audit}"
            )
        return audit

    def prepare(self, save: bool = True) -> DatasetManifest:
        """Scan raw videos, verify integrity, deduplicate, split safely, and build manifest."""
        class_mapping = self._discover_classes()
        external_meta = self._load_external_metadata()
        compiled_regex = (
            re.compile(self.config.dataset.source_group_regex)
            if self.config.dataset.source_group_regex
            else None
        )

        valid_records: list[VideoRecord] = []
        corrupted_videos: list[dict[str, Any]] = []
        duplicate_videos: list[dict[str, Any]] = []
        warnings_list: list[str] = []

        seen_hashes: dict[str, VideoRecord] = {}
        fallback_group_count = 0
        scanned_count = 0

        for label in class_mapping.classes:
            cls_dir = self.raw_dir / label
            if not cls_dir.exists():
                msg = f"Class folder '{cls_dir}' does not exist; 0 videos found for class '{label}'."
                logger.warning(msg)
                warnings_list.append(msg)
                continue

            video_files = sorted(
                p
                for p in cls_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in self.extensions
            )
            logger.info("Scanning class '%s': found %d candidate video file(s).", label, len(video_files))

            for file_path in video_files:
                scanned_count += 1
                rel_path = file_path.relative_to(self.raw_dir).as_posix()
                meta = probe_video(file_path)
                if not meta.readable or meta.num_frames <= 0:
                    corrupted_entry = {
                        "relative_path": rel_path,
                        "absolute_path": str(file_path.resolve()),
                        "label": label,
                        "error": meta.error or "Unreadable or 0-frame video.",
                    }
                    corrupted_videos.append(corrupted_entry)
                    logger.warning("Corrupted/unreadable video skipped: %s (%s)", rel_path, corrupted_entry["error"])
                    continue

                sha256 = compute_file_sha256(file_path)
                if sha256 in seen_hashes:
                    canonical = seen_hashes[sha256]
                    cross_class = canonical.label != label
                    dup_entry = {
                        "relative_path": rel_path,
                        "label": label,
                        "duplicate_of": canonical.relative_path,
                        "canonical_label": canonical.label,
                        "cross_class_conflict": cross_class,
                        "sha256": sha256,
                    }
                    duplicate_videos.append(dup_entry)
                    if cross_class:
                        msg = (
                            f"Cross-class duplicate video detected: '{rel_path}' ({label}) has "
                            f"identical SHA-256 to '{canonical.relative_path}' ({canonical.label})."
                        )
                        logger.warning(msg)
                        warnings_list.append(msg)
                    else:
                        logger.warning(
                            "Duplicate video detected (same hash as '%s'): %s",
                            canonical.relative_path,
                            rel_path,
                        )
                    if self.config.dataset.deduplicate_by_hash:
                        continue

                video_id = f"{label}_{len(valid_records):06d}"
                source_group_id, origin = self._resolve_source_group(
                    relative_path=rel_path,
                    file_stem=file_path.stem,
                    video_id=video_id,
                    external_meta=external_meta,
                    compiled_regex=compiled_regex,
                )
                if origin == "fallback_unique":
                    fallback_group_count += 1

                record = VideoRecord(
                    video_id=video_id,
                    relative_path=rel_path,
                    absolute_path=str(file_path.resolve()),
                    label=label,
                    class_index=class_mapping.class_to_idx[label],
                    split="unassigned",
                    source_group_id=source_group_id,
                    source_group_origin=origin,
                    sha256=sha256,
                    num_frames=meta.num_frames,
                    fps=meta.fps,
                    width=meta.width,
                    height=meta.height,
                    duration_sec=meta.duration_sec,
                    file_size_bytes=file_path.stat().st_size,
                )
                seen_hashes[sha256] = record
                valid_records.append(record)

        # Warn explicitly when source metadata is missing
        if fallback_group_count > 0:
            msg = (
                f"Missing source_group_id metadata for {fallback_group_count}/{len(valid_records)} "
                "video(s). Independent train/val/test splitting across clips originating from the "
                "same long source video CANNOT be guaranteed without metadata.csv or "
                "'<source_id>__clip01.mp4' naming."
            )
            logger.warning(msg)
            warnings_list.append(msg)

        # Split safely by source_group_id
        self._split_groups_stratified(valid_records)
        leakage_audit = self._audit_leakage(valid_records)

        # Compute class and split statistics
        class_counts = {cls: 0 for cls in class_mapping.classes}
        split_counts: dict[str, dict[str, int]] = {
            sp: {cls: 0 for cls in class_mapping.classes} for sp in ("train", "val", "test")
        }
        group_counts_per_class: dict[str, set[str]] = {cls: set() for cls in class_mapping.classes}

        for rec in valid_records:
            class_counts[rec.label] += 1
            split_counts[rec.split][rec.label] += 1
            group_counts_per_class[rec.label].add(rec.source_group_id)

        nonzero_counts = [c for c in class_counts.values() if c > 0]
        imbalance_ratio: float | None = None
        if len(nonzero_counts) >= 2:
            imbalance_ratio = round(max(nonzero_counts) / min(nonzero_counts), 3)
            if imbalance_ratio >= self.config.dataset.imbalance_warn_ratio:
                msg = (
                    f"Class imbalance detected (max/min ratio = {imbalance_ratio:.2f} >= "
                    f"{self.config.dataset.imbalance_warn_ratio:.2f}): {class_counts}. "
                    "Consider collecting more minority-class videos or enabling training.use_class_weights=true."
                )
                logger.warning(msg)
                warnings_list.append(msg)

        for cls, cnt in class_counts.items():
            if cnt == 0:
                msg = f"Class '{cls}' has 0 valid videos."
                logger.warning(msg)
                warnings_list.append(msg)
            else:
                for sp in ("train", "val", "test"):
                    if split_counts[sp][cls] == 0:
                        msg = (
                            f"Split '{sp}' has 0 samples for class '{cls}' "
                            f"(only {len(group_counts_per_class[cls])} unique source group(s))."
                        )
                        logger.warning(msg)
                        warnings_list.append(msg)

        statistics: dict[str, Any] = {
            "total_files_scanned": scanned_count,
            "total_valid_videos": len(valid_records),
            "total_corrupted_videos": len(corrupted_videos),
            "total_duplicate_videos": len(duplicate_videos),
            "class_counts": class_counts,
            "unique_source_groups_per_class": {
                cls: len(grps) for cls, grps in group_counts_per_class.items()
            },
            "split_totals": {sp: sum(split_counts[sp].values()) for sp in ("train", "val", "test")},
            "split_class_counts": split_counts,
            "imbalance_ratio": imbalance_ratio,
            "fallback_ungrouped_videos": fallback_group_count,
        }

        manifest = DatasetManifest(
            manifest_version=MANIFEST_SCHEMA_VERSION,
            created_at=datetime.now(timezone.utc).isoformat(),
            raw_data_dir=str(self.raw_dir.resolve()),
            seed=self.config.dataset.seed,
            split_ratios={
                "train": self.config.dataset.train_ratio,
                "val": self.config.dataset.val_ratio,
                "test": self.config.dataset.test_ratio,
            },
            class_mapping=class_mapping,
            records=valid_records,
            corrupted_videos=corrupted_videos,
            duplicate_videos=duplicate_videos,
            statistics=statistics,
            warnings=warnings_list,
            leakage_audit=leakage_audit,
        )

        if save:
            saved_paths = manifest.save(self.manifests_dir)
            logger.info("Saved dataset manifest artifacts to '%s'.", self.manifests_dir)
            logger.debug("Saved manifest files: %s", {k: str(v) for k, v in saved_paths.items()})

        return manifest
