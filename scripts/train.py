"""CLI tool to train or resume R3D-18 behavior detection model locally on GPU/CPU."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import load_config
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from data.manifest import DatasetManifest
from training.engine import TrainingEngine

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or resume AI Behavior Detection model (Phase 1 - R3D-18)."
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
        help="Optional path to dataset_manifest.json (defaults to paths.manifests_dir).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (.pth) to resume training from.",
    )
    parser.add_argument(
        "--init-weights",
        type=str,
        default=None,
        help="Path to checkpoint (.pth) whose model weights initialize a fresh fine-tuning run.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override compute device ('cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override total number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size (e.g., 4, 2, or 1 for RTX 3070 8GB VRAM).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader num_workers (use 0 if Windows multiprocessing issues occur).",
    )
    parser.add_argument(
        "--smoke-test-batches",
        type=int,
        default=None,
        help="Run only N batches per train/val epoch to verify GPU memory and pipeline health.",
    )
    parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        help="Override model.architecture (e.g., r3d_18, x3d_m, r2plus1d_18, swin3d_t, slowfast_r50, videomae).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from scratch without loading Kinetics-400 pretrained weights.",
    )
    parser.add_argument(
        "--auto-retry-oom",
        action="store_true",
        help="Automatically retry with smaller batch size (4 -> 2 -> 1) on CUDA OOM.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
        if args.device is not None:
            config.training.device = args.device
        if args.epochs is not None:
            config.training.epochs = args.epochs
        if args.batch_size is not None:
            config.training.batch_size = args.batch_size
        if args.num_workers is not None:
            config.training.num_workers = args.num_workers
        if args.architecture is not None:
            config.model.architecture = args.architecture
        if args.no_pretrained:
            config.model.pretrained = False
        if args.auto_retry_oom:
            config.training.auto_retry_on_oom = True
        if args.smoke_test_batches is not None:
            config.training.smoke_test_batches = args.smoke_test_batches
        config.validate()

        setup_logging(
            level=config.logging.level,
            log_dir=config.paths.logs_dir,
            log_filename=config.logging.log_filename,
            log_to_file=config.logging.log_to_file,
        )

        manifest_path = (
            Path(args.manifest)
            if args.manifest is not None
            else Path(config.paths.manifests_dir) / "dataset_manifest.json"
        )
        manifest = DatasetManifest.load(manifest_path)

        engine = TrainingEngine(config=config, manifest=manifest)
        summary = engine.fit(
            resume_path=args.resume,
            smoke_test_batches=args.smoke_test_batches,
            init_weights_path=args.init_weights,
        )

        print("\n=== Training Summary ===")
        print(f"Device              : {summary.device}")
        print(f"Epochs Completed    : {summary.epochs_completed}")
        print(f"Train Batches Run   : {summary.total_train_batches}")
        print(f"Final Batch Size    : {summary.final_batch_size}")
        print(f"Best Epoch          : {summary.best_epoch}")
        print(f"Best {summary.best_metric_name:14s} : {summary.best_metric_value:.4f}")
        print(f"Peak VRAM Allocated : {summary.peak_vram_mb:.1f} MB")
        print(f"Best Checkpoint     : {summary.best_checkpoint_path}")
        print(f"Latest Checkpoint   : {summary.latest_checkpoint_path}")
        if summary.interrupted:
            print("Status              : Interrupted safely (Ctrl+C)")
        elif summary.early_stopped:
            print("Status              : Stopped early by EarlyStopping")
        else:
            print("Status              : Completed")
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Training failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
