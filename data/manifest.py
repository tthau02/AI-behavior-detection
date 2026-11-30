"""Dataset manifest and stable class mapping data structures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from core.exceptions import DatasetError
from utils.io import load_json, save_csv_rows, save_json_atomic

MANIFEST_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class ClassMapping:
    """Stable bidirectional mapping between class names and integer indices."""

    classes: list[str]
    class_to_idx: dict[str, int]
    idx_to_class: dict[int, str]

    @classmethod
    def from_classes(cls, classes: Sequence[str]) -> ClassMapping:
        cleaned = [str(c).strip() for c in classes if str(c).strip()]
        if not cleaned:
            raise DatasetError("Class list cannot be empty.")
        # Preserve explicit order while rejecting duplicates
        seen: set[str] = set()
        ordered: list[str] = []
        for name in cleaned:
            if name in seen:
                raise DatasetError(f"Duplicate class name in class mapping: '{name}'")
            seen.add(name)
            ordered.append(name)
        class_to_idx = {name: idx for idx, name in enumerate(ordered)}
        idx_to_class = {idx: name for idx, name in enumerate(ordered)}
        return cls(classes=ordered, class_to_idx=class_to_idx, idx_to_class=idx_to_class)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClassMapping:
        if "classes" in data and isinstance(data["classes"], list):
            return cls.from_classes(data["classes"])
        if "class_to_idx" in data and isinstance(data["class_to_idx"], dict):
            ordered = [
                name for name, _ in sorted(data["class_to_idx"].items(), key=lambda kv: int(kv[1]))
            ]
            return cls.from_classes(ordered)
        raise DatasetError("Invalid class mapping dictionary.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "classes": list(self.classes),
            "class_to_idx": dict(self.class_to_idx),
            "idx_to_class": {str(k): v for k, v in self.idx_to_class.items()},
        }

    def save(self, path: str | Path) -> Path:
        return save_json_atomic(self.to_dict(), path)

    @classmethod
    def load(cls, path: str | Path) -> ClassMapping:
        file_path = Path(path)
        if not file_path.exists():
            raise DatasetError(f"Class mapping file not found: {file_path}")
        return cls.from_dict(load_json(file_path))

    @property
    def num_classes(self) -> int:
        return len(self.classes)


@dataclass
class VideoRecord:
    """Single validated video sample entry in the dataset manifest."""

    video_id: str
    relative_path: str
    absolute_path: str
    label: str
    class_index: int
    split: str
    source_group_id: str
    source_group_origin: str
    sha256: str
    num_frames: int
    fps: float
    width: int
    height: int
    duration_sec: float
    file_size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoRecord:
        return cls(
            video_id=str(data["video_id"]),
            relative_path=str(data["relative_path"]),
            absolute_path=str(data["absolute_path"]),
            label=str(data["label"]),
            class_index=int(data["class_index"]),
            split=str(data["split"]),
            source_group_id=str(data["source_group_id"]),
            source_group_origin=str(data.get("source_group_origin", "unknown")),
            sha256=str(data["sha256"]),
            num_frames=int(data["num_frames"]),
            fps=float(data["fps"]),
            width=int(data["width"]),
            height=int(data["height"]),
            duration_sec=float(data["duration_sec"]),
            file_size_bytes=int(data.get("file_size_bytes", 0)),
        )


@dataclass
class DatasetManifest:
    """Complete dataset manifest, quality audit, and split report."""

    manifest_version: str
    created_at: str
    raw_data_dir: str
    seed: int
    split_ratios: dict[str, float]
    class_mapping: ClassMapping
    records: list[VideoRecord] = field(default_factory=list)
    corrupted_videos: list[dict[str, Any]] = field(default_factory=list)
    duplicate_videos: list[dict[str, Any]] = field(default_factory=list)
    statistics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    leakage_audit: dict[str, Any] = field(default_factory=dict)

    def get_split_records(self, split: str) -> list[VideoRecord]:
        return [r for r in self.records if r.split == split]

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "created_at": self.created_at,
            "raw_data_dir": self.raw_data_dir,
            "seed": self.seed,
            "split_ratios": dict(self.split_ratios),
            "class_mapping": self.class_mapping.to_dict(),
            "records": [r.to_dict() for r in self.records],
            "corrupted_videos": list(self.corrupted_videos),
            "duplicate_videos": list(self.duplicate_videos),
            "statistics": dict(self.statistics),
            "warnings": list(self.warnings),
            "leakage_audit": dict(self.leakage_audit),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetManifest:
        return cls(
            manifest_version=str(data.get("manifest_version", MANIFEST_SCHEMA_VERSION)),
            created_at=str(data.get("created_at", "")),
            raw_data_dir=str(data.get("raw_data_dir", "")),
            seed=int(data.get("seed", 42)),
            split_ratios=dict(data.get("split_ratios", {})),
            class_mapping=ClassMapping.from_dict(data["class_mapping"]),
            records=[VideoRecord.from_dict(r) for r in data.get("records", [])],
            corrupted_videos=list(data.get("corrupted_videos", [])),
            duplicate_videos=list(data.get("duplicate_videos", [])),
            statistics=dict(data.get("statistics", {})),
            warnings=list(data.get("warnings", [])),
            leakage_audit=dict(data.get("leakage_audit", {})),
        )

    def save(self, manifests_dir: str | Path) -> dict[str, Path]:
        out_dir = Path(manifests_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_json = save_json_atomic(self.to_dict(), out_dir / "dataset_manifest.json")
        class_map_json = self.class_mapping.save(out_dir / "class_mapping.json")
        summary_payload = {
            "manifest_version": self.manifest_version,
            "created_at": self.created_at,
            "raw_data_dir": self.raw_data_dir,
            "seed": self.seed,
            "split_ratios": self.split_ratios,
            "classes": self.class_mapping.classes,
            "statistics": self.statistics,
            "corrupted_count": len(self.corrupted_videos),
            "duplicate_count": len(self.duplicate_videos),
            "warnings": self.warnings,
            "leakage_audit": self.leakage_audit,
        }
        summary_json = save_json_atomic(summary_payload, out_dir / "dataset_summary.json")
        csv_rows = [r.to_dict() for r in self.records]
        fieldnames = (
            list(VideoRecord.__dataclass_fields__.keys()) if not csv_rows else list(csv_rows[0].keys())
        )
        manifest_csv = save_csv_rows(csv_rows, out_dir / "dataset_manifest.csv", fieldnames=fieldnames)
        return {
            "manifest_json": manifest_json,
            "manifest_csv": manifest_csv,
            "class_mapping_json": class_map_json,
            "summary_json": summary_json,
        }

    @classmethod
    def load(cls, manifest_path: str | Path) -> DatasetManifest:
        path = Path(manifest_path)
        if path.is_dir():
            path = path / "dataset_manifest.json"
        if not path.exists():
            raise DatasetError(
                f"Dataset manifest not found at '{path}'. "
                "Run 'python scripts/prepare_dataset.py --config configs/rtx3070.yaml' first."
            )
        return cls.from_dict(load_json(path))
