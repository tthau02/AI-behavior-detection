"""CLI tool to export a trained checkpoint to ONNX and verify ONNX Runtime parity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import ONNXConfig, load_config
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from inference.onnx_exporter import ONNXExporter

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export local behavior detection checkpoint to ONNX and verify numerical parity."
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
        default="configs/rtx3070.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .onnx path (defaults to onnx.output_path in config).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=None,
        help="ONNX opset version override.",
    )
    parser.add_argument(
        "--no-dynamic-batch",
        action="store_true",
        help="Export with static batch_size=1 instead of dynamic batch axis.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Absolute tolerance for PyTorch vs ONNX Runtime parity check.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="Relative tolerance for PyTorch vs ONNX Runtime parity check.",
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
            onnx_cfg = config.onnx
        else:
            setup_logging(log_to_file=False)
            onnx_cfg = ONNXConfig()

        if args.opset is not None:
            onnx_cfg.opset_version = args.opset
        if args.no_dynamic_batch:
            onnx_cfg.dynamic_batch = False
        if args.atol is not None:
            onnx_cfg.atol = args.atol
        if args.rtol is not None:
            onnx_cfg.rtol = args.rtol

        exporter = ONNXExporter(args.weights)
        result = exporter.export(output_path=args.output, onnx_config=onnx_cfg)

        print("\n=== ONNX Export & Parity Verification ===")
        print(f"ONNX Model      : {result.onnx_path}")
        print(f"Metadata Sidecar: {result.metadata_path}")
        print(f"Exporter Backend: {result.exporter_backend}")
        print(f"Dynamic Batch   : {result.dynamic_batch}")
        print(f"Parity Passed   : {result.parity_passed}")
        print(json.dumps(result.parity_results, indent=2))
        return 0
    except BehaviorDetectionError as exc:
        logger.error("ONNX export failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
