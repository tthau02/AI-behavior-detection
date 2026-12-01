"""Download and stage open public fighting, normal, and retail shoplifting datasets cleanly."""

from __future__ import annotations

import argparse
import csv
import io
import re
import shutil
import struct
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import httpx

from _bootstrap import ensure_project_root_on_path

PROJECT_ROOT = ensure_project_root_on_path()

SURV_FIGHT_ZIP_URL = (
    "https://github.com/seymanurakti/fight-detection-surv-dataset/archive/refs/heads/master.zip"
)
HF_34DATA_ZIP_URL = (
    "https://huggingface.co/datasets/34data/shoplifting-videos/resolve/main/data_001.zip"
)
UCF_ANNOTATIONS_URL = (
    "https://huggingface.co/datasets/jinmang2/ucf_crime/resolve/main/"
    "UCF_Crimes-Train-Test-Split/Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
)
UCF_ERTIAM_API = (
    "https://huggingface.co/api/datasets/ertiaM/Anomaly_Detection_in_Surveillance_Videos/tree/main"
)
UCF_ERTIAM_RESOLVE = (
    "https://huggingface.co/datasets/ertiaM/Anomaly_Detection_in_Surveillance_Videos/resolve/main"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download multi-class surveillance behavior datasets.")
    parser.add_argument("--raw-dir", type=str, default="datasets/raw", help="Target datasets/raw directory.")
    parser.add_argument("--downloads-dir", type=str, default="datasets/downloads", help="Staging download directory.")
    parser.add_argument("--max-34data-normal", type=int, default=130, help="Max normal retail clips from 34data.")
    parser.add_argument("--max-ucf-size-mb", type=float, default=38.0, help="Skip single UCF raw videos larger than this MB.")
    return parser.parse_args()


def _parse_surv_videos_txt(text: str) -> dict[str, str]:
    """Map Surveillance Fight clip filename (e.g. fi001.mp4) -> source_group_id."""
    mapping: dict[str, str] = {}
    current_group_idx = 0
    current_group = "surv_unknown"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("http"):
            current_group_idx += 1
            current_group = f"surv_url_{current_group_idx:03d}"
            continue
        m = re.match(r"^((?:fi|nofi)\d+)\s*:", line, flags=re.IGNORECASE)
        if m:
            stem = m.group(1).lower()
            mapping[stem] = current_group
    return mapping


def download_surveillance_fight(
    raw_dir: Path,
    downloads_dir: Path,
    metadata: dict[str, str],
) -> None:
    """Download seymanurakti/fight-detection-surv-dataset (~92 MB, 150 fight + 150 normal)."""
    fight_dir = raw_dir / "fighting"
    normal_dir = raw_dir / "normal"
    existing_surv = list(fight_dir.glob("surv_fi*.mp4")) + list(fight_dir.glob("surv_fi*.avi"))
    existing_norm = list(normal_dir.glob("surv_nofi*.mp4")) + list(normal_dir.glob("surv_nofi*.avi"))
    if len(existing_surv) >= 145 and len(existing_norm) >= 145:
        print(f"[surv-fight] Already present ({len(existing_surv)} fight, {len(existing_norm)} normal). Rebuilding metadata.")
    else:
        tmp_zip = downloads_dir / "surv-fight-master.zip"
        downloads_dir.mkdir(parents=True, exist_ok=True)
        print("[surv-fight] Downloading seymanurakti/fight-detection-surv-dataset...")
        with httpx.stream("GET", SURV_FIGHT_ZIP_URL, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with tmp_zip.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1 << 20):
                    fh.write(chunk)

        videos_txt = ""
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.namelist():
                norm = member.replace("\\", "/")
                if norm.endswith("/videos.txt"):
                    videos_txt = zf.read(member).decode("utf-8", errors="replace")
                elif "/fight/" in norm and norm.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    fname = f"surv_{Path(norm).name}"
                    dst = fight_dir / fname
                    if not dst.exists() or dst.stat().st_size == 0:
                        dst.write_bytes(zf.read(member))
                elif "/noFight/" in norm and norm.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    fname = f"surv_{Path(norm).name}"
                    dst = normal_dir / fname
                    if not dst.exists() or dst.stat().st_size == 0:
                        dst.write_bytes(zf.read(member))
        if videos_txt:
            (downloads_dir / "surv_videos.txt").write_text(videos_txt, encoding="utf-8")
        tmp_zip.unlink(missing_ok=True)

    videos_txt_path = downloads_dir / "surv_videos.txt"
    group_by_stem = _parse_surv_videos_txt(
        videos_txt_path.read_text(encoding="utf-8", errors="replace") if videos_txt_path.exists() else ""
    )
    for folder, cls_name in ((fight_dir, "fighting"), (normal_dir, "normal")):
        for clip in sorted(folder.glob("surv_*")):
            raw_stem = clip.stem.removeprefix("surv_").lower()
            grp = group_by_stem.get(raw_stem, f"surv_{raw_stem}")
            metadata[f"{cls_name}/{clip.name}"] = grp


def _retail34_group_id(filename: str) -> str:
    stem = Path(filename).stem
    m = re.match(r"^(shop_lifter(?:_n)?_\d+)(?:_\d+)?$", stem)
    base = m.group(1) if m else stem
    return f"retail34_{base}"


def _read_remote_zip_directory(client: httpx.Client, url: str) -> tuple[str, list[dict[str, Any]]]:
    head = client.head(url, follow_redirects=True, timeout=30.0)
    head.raise_for_status()
    resolved_url = str(head.url)
    total_size = int(head.headers["content-length"])
    tail = client.get(resolved_url, headers={"Range": f"bytes={max(0, total_size - 65536)}-{total_size - 1}"})
    tail.raise_for_status()
    idx = tail.content.rfind(b"PK\x05\x06")
    if idx < 0:
        raise RuntimeError("Could not locate ZIP End of Central Directory.")
    cd_size, cd_offset = struct.unpack("<II", tail.content[idx + 12 : idx + 20])
    cd_resp = client.get(resolved_url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"})
    cd_resp.raise_for_status()
    buf = cd_resp.content
    pos = 0
    entries: list[dict[str, Any]] = []
    while True:
        p = buf.find(b"PK\x01\x02", pos)
        if p < 0:
            break
        comp_method = struct.unpack("<H", buf[p + 10 : p + 12])[0]
        comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack("<IIHHH", buf[p + 20 : p + 34])
        rel_off = struct.unpack("<I", buf[p + 42 : p + 46])[0]
        name = buf[p + 46 : p + 46 + fn_len].decode("utf-8", errors="replace")
        entries.append(
            {
                "name": name,
                "comp_method": comp_method,
                "comp_sz": comp_sz,
                "uncomp_sz": uncomp_sz,
                "fn_len": fn_len,
                "ex_len": ex_len,
                "rel_off": rel_off,
            }
        )
        pos = p + 46 + fn_len + ex_len + cm_len
    return resolved_url, entries


def _download_zip_entry(client: httpx.Client, resolved_url: str, entry: dict[str, Any], out_path: Path) -> None:
    rel_off = entry["rel_off"]
    approx_end = rel_off + 30 + entry["fn_len"] + entry["ex_len"] + entry["comp_sz"] + 128
    last_exc: Exception | None = None
    for _ in range(3):
        try:
            r = client.get(resolved_url, headers={"Range": f"bytes={rel_off}-{approx_end}"}, timeout=60.0)
            r.raise_for_status()
            raw = r.content
            l_fn, l_ex = struct.unpack("<HH", raw[26:30])
            start = 30 + l_fn + l_ex
            comp_data = raw[start : start + entry["comp_sz"]]
            payload = zlib.decompress(comp_data, -15) if entry["comp_method"] == 8 else comp_data
            out_path.write_bytes(payload)
            return
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def download_retail34_shoplifting(
    raw_dir: Path,
    max_normal: int,
    metadata: dict[str, str],
) -> None:
    """Selectively extract explicitly labeled shoplifting & normal clips from 34data/shoplifting-videos."""
    shop_dir = raw_dir / "shoplifting"
    normal_dir = raw_dir / "normal"
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        resolved_url, entries = _read_remote_zip_directory(client, HF_34DATA_ZIP_URL)
        shop_entries = [e for e in entries if e["name"].startswith("shop_lifter_") and "_n_" not in e["name"]]
        norm_entries = sorted(
            [
                e
                for e in entries
                if "_n_" in e["name"] and not re.search(r"_n_\d+_\d+\.mp4$", e["name"])
            ],
            key=lambda x: x["comp_sz"],
        )[:max_normal]

        print(f"[34data-retail] Extracting {len(shop_entries)} shoplifting + {len(norm_entries)} normal clips via Range HTTP...")
        for idx, entry in enumerate(shop_entries, start=1):
            dst = shop_dir / f"r34_{entry['name']}"
            if not dst.exists() or dst.stat().st_size == 0:
                _download_zip_entry(client, resolved_url, entry, dst)
            metadata[f"shoplifting/{dst.name}"] = _retail34_group_id(entry["name"])
            if idx % 30 == 0 or idx == len(shop_entries):
                print(f"  [34data-retail] shoplifting: {idx}/{len(shop_entries)}")

        for idx, entry in enumerate(norm_entries, start=1):
            dst = normal_dir / f"r34_{entry['name']}"
            if not dst.exists() or dst.stat().st_size == 0:
                _download_zip_entry(client, resolved_url, entry, dst)
            metadata[f"normal/{dst.name}"] = _retail34_group_id(entry["name"])
            if idx % 30 == 0 or idx == len(norm_entries):
                print(f"  [34data-retail] normal: {idx}/{len(norm_entries)}")


def _slice_subclip(
    src_video: Path,
    start_frame: int,
    end_frame: int,
    dst_path: Path,
) -> bool:
    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        return False
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w <= 0 or h <= 0:
            return False
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_frame))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(dst_path), fourcc, fps, (w, h))
        if not out.isOpened():
            return False
        written = 0
        try:
            for _ in range(max(1, end_frame - start_frame)):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                out.write(frame)
                written += 1
        finally:
            out.release()
        if written < 16:
            dst_path.unlink(missing_ok=True)
            return False
        return True
    finally:
        cap.release()


def download_ucf_crime_annotated(
    raw_dir: Path,
    downloads_dir: Path,
    max_file_mb: float,
    metadata: dict[str, str],
) -> None:
    """Download compact annotated UCF-Crime Shoplifting & Fighting videos and extract crisp temporal clips."""
    tmp_dir = downloads_dir / "ucf_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        ann_resp = client.get(UCF_ANNOTATIONS_URL)
        ann_resp.raise_for_status()
        ann_map: dict[str, tuple[str, list[tuple[int, int]]]] = {}
        for line in ann_resp.text.splitlines():
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            fname, cls_raw = parts[0], parts[1]
            if cls_raw not in ("Shoplifting", "Fighting"):
                continue
            target_cls = "shoplifting" if cls_raw == "Shoplifting" else "fighting"
            intervals: list[tuple[int, int]] = []
            s1, e1, s2, e2 = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
            if s1 >= 0 and e1 > s1:
                intervals.append((s1, e1))
            if s2 >= 0 and e2 > s2:
                intervals.append((s2, e2))
            if intervals:
                ann_map[fname] = (target_cls, intervals)

        candidates: list[tuple[str, str, str, list[tuple[int, int]]]] = []
        for subpath in ("Anomaly-Videos-Part-4/Shoplifting", "Anomaly-Videos-Part-2/Fighting"):
            tree = client.get(f"{UCF_ERTIAM_API}/{subpath}")
            tree.raise_for_status()
            for item in tree.json():
                name = Path(item["path"]).name
                size_mb = float(item.get("size", 0)) / 1e6
                if name in ann_map and size_mb <= max_file_mb:
                    target_cls, intervals = ann_map[name]
                    candidates.append((item["path"], name, target_cls, intervals))

        print(f"[ucf-crime] Processing {len(candidates)} annotated Shoplifting/Fighting videos (<= {max_file_mb} MB)...")
        for remote_path, fname, target_cls, intervals in candidates:
            stem = Path(fname).stem
            existing = list((raw_dir / target_cls).glob(f"ucf_{stem}_ev*.mp4"))
            if existing:
                for p in existing:
                    metadata[f"{target_cls}/{p.name}"] = f"ucf_{stem}"
                for p in (raw_dir / "normal").glob(f"ucf_{stem}_norm*.mp4"):
                    metadata[f"normal/{p.name}"] = f"ucf_{stem}"
                continue

            tmp_mp4 = tmp_dir / fname
            dl_url = f"{UCF_ERTIAM_RESOLVE}/{remote_path}"
            with client.stream("GET", dl_url) as r:
                r.raise_for_status()
                with tmp_mp4.open("wb") as fh:
                    for chunk in r.iter_bytes(chunk_size=1 << 20):
                        fh.write(chunk)

            cap = cv2.VideoCapture(str(tmp_mp4))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()

            subclip_frames = int(round(fps * 3.5))
            ev_count = 0
            for s, e in intervals:
                if ev_count >= 3:
                    break
                cur = s
                while cur + 24 < e and ev_count < 3:
                    clip_end = min(e + int(fps * 0.5), cur + subclip_frames)
                    out_file = raw_dir / target_cls / f"ucf_{stem}_ev{ev_count + 1}.mp4"
                    if _slice_subclip(tmp_mp4, cur, clip_end, out_file):
                        metadata[f"{target_cls}/{out_file.name}"] = f"ucf_{stem}"
                        ev_count += 1
                    cur += subclip_frames

            # Extract at most 1 clean non-event window with >= 150 frames buffer away from any anomaly
            margin = max(150, int(fps * 5))
            norm_slots: list[tuple[int, int]] = []
            earliest = min(s for s, _ in intervals)
            latest = max(e for _, e in intervals)
            if earliest - margin >= subclip_frames:
                norm_slots.append((0, subclip_frames))
            elif total_frames - (latest + margin) >= subclip_frames:
                start_n = latest + margin
                norm_slots.append((start_n, start_n + subclip_frames))
            for n_idx, (ns, ne) in enumerate(norm_slots[:1], start=1):
                norm_file = raw_dir / "normal" / f"ucf_{stem}_norm{n_idx}.mp4"
                if _slice_subclip(tmp_mp4, ns, ne, norm_file):
                    metadata[f"normal/{norm_file.name}"] = f"ucf_{stem}"

            tmp_mp4.unlink(missing_ok=True)
            print(f"  [ucf-crime] {fname} -> {ev_count} {target_cls}, {len(norm_slots[:1])} normal")

    shutil.rmtree(tmp_dir, ignore_errors=True)


def write_metadata(raw_dir: Path, metadata: dict[str, str]) -> None:
    out_csv = raw_dir / "metadata.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["relative_path", "source_group_id"])
        for rel_path in sorted(metadata.keys()):
            writer.writerow([rel_path, metadata[rel_path]])
    print(f"Wrote {len(metadata)} metadata rows -> {out_csv}")


def main() -> None:
    args = parse_args()
    raw_dir = (PROJECT_ROOT / args.raw_dir).resolve()
    downloads_dir = (PROJECT_ROOT / args.downloads_dir).resolve()
    for cls_name in ("normal", "fighting", "shoplifting"):
        (raw_dir / cls_name).mkdir(parents=True, exist_ok=True)
    gitkeep = raw_dir / "shoplifting" / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.write_text("", encoding="utf-8")

    metadata: dict[str, str] = {}
    download_surveillance_fight(raw_dir, downloads_dir, metadata)
    download_retail34_shoplifting(raw_dir, args.max_34data_normal, metadata)
    download_ucf_crime_annotated(raw_dir, downloads_dir, args.max_ucf_size_mb, metadata)
    write_metadata(raw_dir, metadata)

    counts: dict[str, int] = defaultdict(int)
    for rel in metadata:
        counts[rel.split("/", 1)[0]] += 1
    print("Dataset download complete! Class totals:", dict(counts))


if __name__ == "__main__":
    main()
