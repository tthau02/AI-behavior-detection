"""CLI tool for Temperature Scaling calibration and validation-only threshold optimization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import CalibrationConfig, load_config
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from data.manifest import DatasetManifest
from training.calibration import ModelCalibrator

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate model probabilities via Temperature Scaling and optimize "
            "confidence_threshold on the validation split (never test split)."
        )
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to local trained checkpoint (.pth).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase2_rtx3070.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to dataset_manifest.json (defaults to paths.manifests_dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write calibration report, CSV sweep, and PNG charts.",
    )
    parser.add_argument(
        "--output-weights",
        type=str,
        default=None,
        help="Optional path to save calibrated checkpoint containing temperature & threshold.",
    )
    parser.add_argument(
        "--alert-class",
        type=str,
        default=None,
        help="Alert class to control false positives for (default: fighting).",
    )
    parser.add_argument(
        "--max-fpr",
        type=float,
        default=None,
        help="Maximum acceptable false positive rate on validation set (default: 0.05).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size override for validation logit collection.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader num_workers override.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config_path = Path(args.config)
        if not config_path.exists():
            config_path = Path("configs/rtx3070.yaml")
        config = load_config(config_path) if config_path.exists() else None

        if config is not None:
            setup_logging(
                level=config.logging.level,
                log_dir=config.paths.logs_dir,
                log_filename=config.logging.log_filename,
                log_to_file=config.logging.log_to_file,
            )
            cal_cfg = config.calibration
        else:
            setup_logging(log_to_file=False)
            cal_cfg = CalibrationConfig()

        if args.output_dir is not None:
            cal_cfg.output_dir = args.output_dir
        if args.alert_class is not None:
            cal_cfg.alert_class = args.alert_class
        if args.max_fpr is not None:
            cal_cfg.max_fpr = args.max_fpr

        manifest_path = (
            Path(args.manifest)
            if args.manifest is not None
            else Path(config.paths.manifests_dir if config else "datasets/manifests") / "dataset_manifest.json"
        )
        manifest = DatasetManifest.load(manifest_path)

        calibrator = ModelCalibrator(
            checkpoint_path=args.weights,
            config=config,
            device_override=args.device,
        )
        result = calibrator.calibrate(
            manifest=manifest,
            calibration_config=cal_cfg,
            output_checkpoint_path=args.output_weights,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            amp_enabled=(config.evaluation.amp_enabled if config else True),
        )

        summary = {
            "split": result.split,
            "temperature": round(result.temperature, 6),
            "alert_class": result.alert_class,
            "recommended_confidence_threshold": result.recommended_threshold,
            "nll_before": result.before_metrics["nll"],
            "nll_after": result.after_metrics["nll"],
            "ece_before": result.before_metrics["ece"],
            "ece_after": result.after_metrics["ece"],
            "brier_before": result.before_metrics["brier_score"],
            "brier_after": result.after_metrics["brier_score"],
            "at_recommended_threshold": result.threshold_optimization["at_recommended_threshold"],
            "calibrated_checkpoint": str(result.calibrated_checkpoint_path) if result.calibrated_checkpoint_path else None,
            "artifacts": {k: str(v) for k, v in result.artifact_paths.items()},
        }
        print("\n=== Calibration & Threshold Optimization Summary ===")
        print(json.dumps(summary, indent=2))
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Calibration failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
