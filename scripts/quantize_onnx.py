"""CLI tool to compress checkpoints (slim .pth + ONNX FP32 + ONNX INT8) for fast CPU deployment."""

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
from data.manifest import DatasetManifest
from inference.onnx_exporter import ONNXExporter
from inference.quantizer import quantize_onnx_model
from models.checkpoint import export_inference_checkpoint

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compress a trained model for lightweight CPU deployment (slim .pth + ONNX INT8)."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Input trained checkpoint (.pth) to export to ONNX and quantize.",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Existing FP32 .onnx model to quantize directly (skips ONNX export).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output INT8 .onnx path (default: <stem>_int8.onnx).",
    )
    parser.add_argument(
        "--slim-pth",
        type=str,
        default=None,
        help="Optional path to also write a slim inference-only .pth (without optimizer states).",
    )
    parser.add_argument(
        "--slim-fp16",
        action="store_true",
        help="Save slim inference-only .pth weights in FP16 (~66MB for R3D-18).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="static_qdq",
        choices=["static_qdq", "dynamic"],
        help="Quantization mode ('static_qdq' quantizes 3D Conv + Linear for ~4x size reduction).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional dataset_manifest.json to draw real validation clips for static INT8 calibration.",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=16,
        help="Number of validation clips for static INT8 calibration.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="CPU threads for ONNX Runtime latency benchmark (e.g., 4 for Intel i3/i5 10100).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rtx3070.yaml",
        help="Optional YAML config.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(log_to_file=False)
    try:
        if args.weights is None and args.onnx is None:
            raise BehaviorDetectionError("Provide either --weights <.pth> or --onnx <.onnx>.")

        cfg = load_config(args.config) if Path(args.config).exists() else None
        report: dict[str, object] = {}

        if args.slim_pth and args.weights:
            report["slim_checkpoint"] = export_inference_checkpoint(
                checkpoint_path=args.weights,
                output_path=args.slim_pth,
                fp16=args.slim_fp16,
            )

        if args.onnx is not None:
            fp32_onnx = Path(args.onnx)
        else:
            assert args.weights is not None
            onnx_cfg = cfg.onnx if cfg is not None else ONNXConfig()
            out_fp32 = Path(args.output).with_name(f"{Path(args.output).stem}_fp32.onnx") if args.output else Path(onnx_cfg.output_path)
            exp_res = ONNXExporter(args.weights).export(output_path=out_fp32, onnx_config=onnx_cfg)
            fp32_onnx = exp_res.onnx_path
            report["fp32_export"] = {
                "onnx_path": str(exp_res.onnx_path),
                "size_mb": round(exp_res.onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
                "backend": exp_res.exporter_backend,
                "parity_passed": exp_res.parity_passed,
            }

        cal_videos: list[str] = []
        manifest_candidate = (
            Path(args.manifest)
            if args.manifest
            else Path(cfg.paths.manifests_dir if cfg else "datasets/manifests") / "dataset_manifest.json"
        )
        if manifest_candidate.exists():
            manifest = DatasetManifest.load(manifest_candidate)
            # Strictly use validation split for calibration (never test split!)
            val_recs = manifest.get_split_records("val") or manifest.get_split_records("train")
            cal_videos = [r.absolute_path for r in val_recs[: args.calibration_samples]]

        quant_res = quantize_onnx_model(
            onnx_path=fp32_onnx,
            output_path=args.output,
            mode=args.mode,
            calibration_videos=cal_videos if cal_videos else None,
            num_calibration_samples=args.calibration_samples,
            cpu_threads=args.cpu_threads,
        )
        report["quantization"] = quant_res.to_dict()

        print("\n=== Model Compression & CPU Quantization Summary ===")
        print(json.dumps(report, indent=2))
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Quantization failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
