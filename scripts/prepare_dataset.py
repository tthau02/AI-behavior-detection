"""CLI tool to scan raw video datasets, detect duplicates/corruptions, and create leakage-safe splits."""

from __future__ import annotations

import argparse
import json
import sys

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import load_config
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from data.manager import DatasetManager

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare dataset manifest, class mapping, duplicate audit, and leakage-safe splits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rtx3070.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Optional override for raw dataset directory.",
    )
    parser.add_argument(
        "--manifests-dir",
        type=str,
        default=None,
        help="Optional override for output manifests directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for dataset split random seed.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
        if args.raw_dir is not None:
            config.paths.raw_data_dir = args.raw_dir
        if args.manifests_dir is not None:
            config.paths.manifests_dir = args.manifests_dir
        if args.seed is not None:
            config.dataset.seed = args.seed
        config.validate()

        setup_logging(
            level=config.logging.level,
            log_dir=config.paths.logs_dir,
            log_filename=config.logging.log_filename,
            log_to_file=config.logging.log_to_file,
        )

        manager = DatasetManager(config)
        manifest = manager.prepare(save=True)

        print("\n=== Dataset Preparation Summary ===")
        print(json.dumps(manifest.statistics, indent=2))
        print(f"\nLeakage audit passed: {manifest.leakage_audit.get('passed')}")
        if manifest.warnings:
            print("\nWarnings:")
            for w in manifest.warnings:
                print(f"  - {w}")
        print(f"\nManifest artifacts written to: {config.paths.manifests_dir}")
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Dataset preparation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
