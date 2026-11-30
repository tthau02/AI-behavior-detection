"""CLI tool to compile an exported ONNX behavior model into a TensorRT FP16 engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from inference.accelerators import check_tensorrt_availability, export_onnx_to_tensorrt
from utils.io import load_json

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a TensorRT FP16/FP32 engine from an exported ONNX behavior model."
    )
    parser.add_argument("--onnx", type=str, required=True, help="Path to exported .onnx model.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output TensorRT .engine path (defaults to <onnx_stem>.engine).",
    )
    parser.add_argument("--fp32", action="store_true", help="Build FP32 engine instead of FP16.")
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--opt-batch", type=int, default=2)
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--workspace-mb", type=int, default=2048)
    parser.add_argument("--check-only", action="store_true", help="Only inspect TensorRT host availability.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(log_to_file=False)
    status = check_tensorrt_availability()
    if args.check_only:
        print(json.dumps(status, indent=2))
        return 0 if status["available"] else 1

    try:
        onnx_path = Path(args.onnx)
        meta_path = onnx_path.with_suffix(".metadata.json")
        num_frames = 16
        image_size = 112
        if meta_path.exists():
            meta = load_json(meta_path)
            prep = meta.get("preprocessing", {})
            num_frames = int(prep.get("num_frames", 16))
            image_size = int(prep.get("image_size", 112))

        out_engine = Path(args.output) if args.output else onnx_path.with_suffix(".engine")
        result = export_onnx_to_tensorrt(
            onnx_path=onnx_path,
            engine_path=out_engine,
            fp16=not args.fp32,
            min_batch=args.min_batch,
            opt_batch=args.opt_batch,
            max_batch=args.max_batch,
            num_frames=num_frames,
            image_size=image_size,
            workspace_mb=args.workspace_mb,
        )
        print("\n=== TensorRT Engine Export Complete ===")
        print(json.dumps(result, indent=2))
        return 0
    except BehaviorDetectionError as exc:
        logger.error("TensorRT export failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
