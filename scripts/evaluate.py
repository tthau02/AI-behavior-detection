"""CLI tool to evaluate a trained checkpoint on the independent test or validation split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import load_config
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from data.manifest import DatasetManifest
from training.evaluator import ModelEvaluator

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a locally trained behavior detection checkpoint."
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to local model checkpoint (.pth), e.g., checkpoints/best/best_model.pth.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rtx3070.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to dataset_manifest.json (defaults to paths.manifests_dir).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["test", "val", "train"],
        help="Dataset split to evaluate (defaults to config evaluation.split, i.e., test).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write JSON, CSV, classification report, and PNG charts.",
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
        help="Evaluation batch size override.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Evaluation DataLoader num_workers override.",
    )
    parser.add_argument(
        "--training-metrics",
        type=str,
        default=None,
        help="Optional path to training_metrics.json for plotting training curves.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config) if Path(args.config).exists() else None
        if config is not None:
            setup_logging(
                level=config.logging.level,
                log_dir=config.paths.logs_dir,
                log_filename=config.logging.log_filename,
                log_to_file=config.logging.log_to_file,
            )
        else:
            setup_logging(log_to_file=False)

        manifest_path = (
            Path(args.manifest)
            if args.manifest is not None
            else Path(config.paths.manifests_dir if config else "datasets/manifests") / "dataset_manifest.json"
        )
        manifest = DatasetManifest.load(manifest_path)

        split = args.split or (config.evaluation.split if config else "test")
        training_metrics = args.training_metrics
        if training_metrics is None and config is not None:
            candidate = Path(config.paths.logs_dir) / "training_metrics.json"
            if candidate.exists():
                training_metrics = str(candidate)

        evaluator = ModelEvaluator(
            checkpoint_path=args.weights,
            config=config,
            device_override=args.device,
        )
        result = evaluator.evaluate(
            manifest=manifest,
            split=split,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            amp_enabled=(config.evaluation.amp_enabled if config else True),
            training_metrics_json=training_metrics,
        )

        m = result.metrics
        print(f"\n=== Evaluation Results ({result.split} split) ===")
        print(f"Samples        : {m['num_samples']}")
        print(f"Accuracy       : {m['accuracy']:.4f}")
        print(f"Macro Precision: {m['macro_precision']:.4f}")
        print(f"Macro Recall   : {m['macro_recall']:.4f}")
        print(f"Macro F1       : {m['macro_f1']:.4f}")
        print(f"Weighted F1    : {m['weighted_f1']:.4f}")
        print(f"ROC-AUC        : {m['roc_auc']} ({m['roc_auc_note']})")
        if m.get("false_alarm_analysis"):
            print("\nFalse Alarm Analysis:")
            print(json.dumps(m["false_alarm_analysis"], indent=2))
        print("\nClassification Report:")
        print(m["classification_report_text"])
        print("Saved Artifacts:")
        for key, path in result.artifact_paths.items():
            print(f"  - {key}: {path}")
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
