"""Unit tests for DatasetManager: discovery, mapping, corruptions, duplicates, imbalance, leakage."""

from __future__ import annotations

import shutil
from pathlib import Path

from core.config import AppConfig
from data.manager import DatasetManager
from data.manifest import ClassMapping, DatasetManifest
from utils.synthetic import create_synthetic_video


def test_dataset_discovery_class_mapping_and_reproducible_splits(
    synthetic_workspace: tuple[AppConfig, Path],
) -> None:
    cfg, _ = synthetic_workspace
    mgr = DatasetManager(cfg)
    m1 = mgr.prepare(save=True)
    m2 = mgr.prepare(save=False)

    assert m1.class_mapping.classes == ["normal", "fighting"]
    assert m1.class_mapping.class_to_idx == {"normal": 0, "fighting": 1}
    assert m1.statistics["total_valid_videos"] == 20
    assert m1.leakage_audit["passed"] is True
    assert any(r.source_group_id == "synth_normal_src00" for r in m1.records)

    # Determinism check with fixed seed
    split_map_1 = {r.relative_path: r.split for r in m1.records}
    split_map_2 = {r.relative_path: r.split for r in m2.records}
    assert split_map_1 == split_map_2

    # Verify manifest and class mapping artifacts persisted and reload cleanly
    reloaded = DatasetManifest.load(cfg.paths.manifests_dir)
    assert len(reloaded.records) == len(m1.records)
    reloaded_map = ClassMapping.load(Path(cfg.paths.manifests_dir) / "class_mapping.json")
    assert reloaded_map.class_to_idx == m1.class_mapping.class_to_idx


def test_corrupted_and_duplicate_video_detection(
    synthetic_workspace: tuple[AppConfig, Path],
) -> None:
    cfg, _ = synthetic_workspace
    raw_dir = Path(cfg.paths.raw_data_dir)

    # Pick a valid video BEFORE writing corrupted files so alphabetical sort doesn't grab corrupt_garbage.mp4
    existing_normal = sorted((raw_dir / "normal").glob("*.mp4"))[0]

    # Add corrupted garbage .mp4 and 0-byte .avi
    (raw_dir / "normal" / "corrupt_garbage.mp4").write_bytes(b"not a real video payload")
    (raw_dir / "fighting" / "empty_zero.avi").write_bytes(b"")

    # Add exact byte duplicate within same class and cross-class duplicate
    shutil.copy2(existing_normal, raw_dir / "normal" / "dup_same_class.mp4")
    shutil.copy2(existing_normal, raw_dir / "fighting" / "dup_cross_class.mp4")

    manifest = DatasetManager(cfg).prepare(save=False)

    assert len(manifest.corrupted_videos) == 2
    assert len(manifest.duplicate_videos) == 2
    assert any(d["cross_class_conflict"] for d in manifest.duplicate_videos)
    assert manifest.leakage_audit["passed"] is True

    # Ensure zero content-hash overlap across splits
    train_hashes = {r.sha256 for r in manifest.get_split_records("train")}
    val_hashes = {r.sha256 for r in manifest.get_split_records("val")}
    test_hashes = {r.sha256 for r in manifest.get_split_records("test")}
    assert train_hashes.isdisjoint(val_hashes)
    assert train_hashes.isdisjoint(test_hashes)
    assert val_hashes.isdisjoint(test_hashes)


def test_source_group_leakage_prevention_via_metadata_csv(tmp_path: Path) -> None:
    cfg = AppConfig()
    raw_dir = tmp_path / "raw"
    cfg.paths.raw_data_dir = str(raw_dir)
    cfg.paths.manifests_dir = str(tmp_path / "manifests")
    cfg.dataset.source_group_regex = None  # Force reliance on metadata.csv

    meta_lines = ["relative_path,source_group_id"]
    seed_i = 1
    for cls_name in ("normal", "fighting"):
        for grp in range(5):
            for clip_idx in range(3):
                rel = f"{cls_name}/cam_{cls_name}_{grp}_{clip_idx}.mp4"
                create_synthetic_video(raw_dir / rel, num_frames=12, fps=10.0, pattern=cls_name, seed=seed_i)
                seed_i += 1
                meta_lines.append(f"{rel},source_{cls_name}_{grp}")

    (raw_dir / "metadata.csv").write_text("\n".join(meta_lines), encoding="utf-8")

    manifest = DatasetManager(cfg).prepare(save=False)
    assert manifest.leakage_audit["passed"] is True
    assert manifest.statistics["fallback_ungrouped_videos"] == 0

    # Every clip from the same source_group_id must belong to a single split
    group_to_splits: dict[str, set[str]] = {}
    for rec in manifest.records:
        group_to_splits.setdefault(rec.source_group_id, set()).add(rec.split)
    assert all(len(splits) == 1 for splits in group_to_splits.values())


def test_missing_source_metadata_emits_warning_and_imbalance_warning(tmp_path: Path) -> None:
    cfg = AppConfig()
    raw_dir = tmp_path / "raw"
    cfg.paths.raw_data_dir = str(raw_dir)
    cfg.paths.manifests_dir = str(tmp_path / "manifests")
    cfg.dataset.imbalance_warn_ratio = 2.0

    # 9 normal vs 3 fighting -> imbalance ratio 3.0, and plain filenames with no group metadata
    for i in range(9):
        create_synthetic_video(raw_dir / "normal" / f"plain_n_{i}.mp4", num_frames=12, seed=100 + i)
    for i in range(3):
        create_synthetic_video(raw_dir / "fighting" / f"plain_f_{i}.mp4", num_frames=12, seed=200 + i)

    manifest = DatasetManager(cfg).prepare(save=False)
    assert manifest.statistics["fallback_ungrouped_videos"] == 12
    assert manifest.statistics["imbalance_ratio"] == 3.0
    assert any("Missing source_group_id metadata" in w for w in manifest.warnings)
    assert any("Class imbalance detected" in w for w in manifest.warnings)


def test_extensible_classes_via_config_only(tmp_path: Path) -> None:
    cfg = AppConfig()
    raw_dir = tmp_path / "raw"
    cfg.paths.raw_data_dir = str(raw_dir)
    cfg.paths.manifests_dir = str(tmp_path / "manifests")
    cfg.dataset.classes = ["normal", "fighting", "falling", "running"]

    seed_i = 1
    for cls_name in cfg.dataset.classes:
        for grp in range(4):
            create_synthetic_video(
                raw_dir / cls_name / f"{cls_name}_s{grp}__clip01.mp4",
                num_frames=16,
                seed=seed_i,
            )
            seed_i += 1

    manifest = DatasetManager(cfg).prepare(save=False)
    assert manifest.class_mapping.classes == ["normal", "fighting", "falling", "running"]
    assert manifest.class_mapping.num_classes == 4
    assert manifest.leakage_audit["passed"] is True
