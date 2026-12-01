"""Stage downloaded tcc-shoplifting datasets (DCSASS, MNNIT, Dataset 2.0) into datasets/raw cleanly.

Preserves all existing files and metadata rows in datasets/raw/ without modifying or deleting them.
Assigns exact source_group_id per original camera/video source to prevent cross-split leakage.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage downloaded shoplifting datasets into datasets/raw with leakage-safe metadata.csv."
    )
    parser.add_argument(
        "--downloads-dir",
        type=str,
        default="datasets/downloads/tcc-shoplifting",
        help="Path to downloaded menezes-luis/tcc-shoplifting folder.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="datasets/raw",
        help="Target datasets/raw directory.",
    )
    parser.add_argument(
        "--max-dcsass-normal-per-source",
        type=int,
        default=12,
        help="Cap DCSASS normal clips per source video to keep class balance reasonable (0 = all).",
    )
    return parser.parse_args()


def _load_existing_metadata(meta_csv: Path) -> dict[str, str]:
    existing: dict[str, str] = {}
    if not meta_csv.exists():
        return existing
    with meta_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rel = (row.get("relative_path") or row.get("path") or "").replace("\\", "/").strip()
            grp = (row.get("source_group_id") or "").strip()
            if rel and grp:
                existing[rel] = grp
    return existing


def _save_metadata(meta_csv: Path, mapping: dict[str, str]) -> None:
    meta_csv.parent.mkdir(parents=True, exist_ok=True)
    with meta_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["relative_path", "source_group_id"])
        for rel in sorted(mapping.keys()):
            writer.writerow([rel, mapping[rel]])


def _copy_if_missing(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return False
    shutil.copy2(src, dst)
    return True


def main() -> int:
    args = parse_args()
    dl_root = Path(args.downloads_dir)
    raw_dir = Path(args.raw_dir)
    shop_dir = raw_dir / "shoplifting"
    norm_dir = raw_dir / "normal"
    shop_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    if not dl_root.exists():
        print(f"ERROR: Download directory not found: {dl_root}")
        return 1

    meta_csv = raw_dir / "metadata.csv"
    metadata = _load_existing_metadata(meta_csv)
    counts = {"dcsass_shop": 0, "dcsass_norm": 0, "mnnit_shop": 0, "mnnit_norm": 0, "ds2_shop": 0, "ds2_norm": 0, "ds2_see_and_let": 0}

    # 1. DCSASS_Dataset (exact clip labels in Shoplifting.csv, grouped by parent source video folder)
    dcsass_dir = dl_root / "DCSASS_Dataset"
    dcsass_csv = dcsass_dir / "Shoplifting.csv"
    if dcsass_csv.exists():
        label_by_stem: dict[str, int] = {}
        with dcsass_csv.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) >= 3 and parts[2] in ("0", "1"):
                    label_by_stem[parts[0]] = int(parts[2])

        per_source_norm: dict[str, int] = {}
        for clip_path in sorted(dcsass_dir.rglob("*")):
            if not clip_path.is_file() or clip_path.suffix.lower() not in VIDEO_EXTS:
                continue
            stem = clip_path.stem
            if stem not in label_by_stem:
                continue
            source_video_name = clip_path.parent.name.replace(".mp4", "")
            group_id = f"dcsass:{source_video_name}"
            lbl = label_by_stem[stem]
            if lbl == 1:
                dst_name = f"dcsass_{clip_path.name}"
                _copy_if_missing(clip_path, shop_dir / dst_name)
                metadata[f"shoplifting/{dst_name}"] = group_id
                counts["dcsass_shop"] += 1
            else:
                cap = int(args.max_dcsass_normal_per_source)
                used = per_source_norm.get(group_id, 0)
                if cap > 0 and used >= cap:
                    continue
                per_source_norm[group_id] = used + 1
                dst_name = f"dcsass_{clip_path.name}"
                _copy_if_missing(clip_path, norm_dir / dst_name)
                metadata[f"normal/{dst_name}"] = group_id
                counts["dcsass_norm"] += 1

    # 2. Shoplifting - MNNIT (CC BY 4.0)
    mnnit_dir = dl_root / "Shoplifting - MNNIT"
    for sub_name, target_cls, key in (
        ("Shoplifting", "shoplifting", "mnnit_shop"),
        ("Normal", "normal", "mnnit_norm"),
    ):
        src_sub = mnnit_dir / sub_name
        if not src_sub.exists():
            continue
        for clip_path in sorted(src_sub.rglob("*")):
            if not clip_path.is_file() or clip_path.suffix.lower() not in VIDEO_EXTS:
                continue
            dst_name = f"mnnit_{sub_name.lower()}_{clip_path.name}"
            target_dir = shop_dir if target_cls == "shoplifting" else norm_dir
            _copy_if_missing(clip_path, target_dir / dst_name)
            metadata[f"{target_cls}/{dst_name}"] = f"mnnit:{sub_name.lower()}:{clip_path.stem}"
            counts[key] += 1

    # 3. Shoplifting Dataset 2.0 (includes 'see and let' hard negatives -> normal!)
    ds2_dir = dl_root / "Shoplifting Dataset 2.0"
    for sub_name, target_cls, prefix, key in (
        ("shoplifting", "shoplifting", "ds2_shop", "ds2_shop"),
        ("normal", "normal", "ds2_norm", "ds2_norm"),
        ("see and let", "normal", "ds2_seelet", "ds2_see_and_let"),
    ):
        src_sub = ds2_dir / sub_name
        if not src_sub.exists():
            continue
        for clip_path in sorted(src_sub.rglob("*")):
            if not clip_path.is_file() or clip_path.suffix.lower() not in VIDEO_EXTS:
                continue
            safe_name = clip_path.name.replace(" ", "_")
            dst_name = f"{prefix}_{safe_name}"
            target_dir = shop_dir if target_cls == "shoplifting" else norm_dir
            _copy_if_missing(clip_path, target_dir / dst_name)
            metadata[f"{target_cls}/{dst_name}"] = f"ds2:{prefix}:{clip_path.stem.replace(' ', '_')}"
            counts[key] += 1

    _save_metadata(meta_csv, metadata)
    print("=== Staged Shoplifting Datasets Summary ===")
    for k, v in counts.items():
        print(f"  {k:<18}: {v}")
    print(f"  total metadata rows: {len(metadata)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
