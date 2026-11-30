"""CLI tool to predict human behaviors on recorded video files using sliding windows."""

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
from inference.predictor import VideoPredictor

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict behavior classes from a recorded video using sliding windows."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to local checkpoint (.pth) when using pytorch backend.",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Path to exported .onnx model when using --backend onnx_cuda or onnx_cpu.",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default=None,
        help="Path to TensorRT .engine when using --backend tensorrt.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="pytorch",
        choices=["pytorch", "onnx_cuda", "onnx_cpu", "tensorrt"],
        help="Inference acceleration backend.",
    )
    parser.add_argument(
        "--roi-tracking",
        action="store_true",
        help="Enable YOLO + ByteTrack interaction cluster ROI cropping before classification.",
    )
    parser.add_argument(
        "--detector-backend",
        type=str,
        default=None,
        choices=["yolo", "motion_fallback"],
        help="Override person detector backend when --roi-tracking is enabled.",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to input video file (.mp4, .avi, .mov, .mkv).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rtx3070.yaml",
        help="Path to optional YAML configuration file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run inference on ('cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=None,
        help="Sliding window duration in seconds.",
    )
    parser.add_argument(
        "--stride-sec",
        type=float,
        default=None,
        help="Sliding window stride in seconds.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Confidence threshold below which predictions are marked 'uncertain'.",
    )
    parser.add_argument(
        "--output-video",
        type=str,
        default=None,
        help="Optional path to export annotated overlay video (.mp4).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to export JSON predictions report.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live preview window while rendering overlay.",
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

        device = args.device or (config.inference.device if config else "cuda")
        amp_enabled = config.inference.amp_enabled if config else True
        uncertain_label = config.inference.uncertain_label if config else "uncertain"
        det_cfg = config.detection if config else None
        if args.roi_tracking:
            from core.config import DetectionTrackingConfig

            det_cfg = det_cfg or DetectionTrackingConfig()
            det_cfg.enabled = True
            det_cfg.device = device
            if args.detector_backend is not None:
                det_cfg.detector_backend = args.detector_backend

        predictor = VideoPredictor(
            checkpoint_path=args.weights,
            device=device,
            amp_enabled=amp_enabled,
            config=config,
            backend=args.backend,
            onnx_path=args.onnx,
            tensorrt_engine_path=args.engine,
            detection_config=det_cfg if (det_cfg and det_cfg.enabled) else None,
        )
        result = predictor.predict_video(
            video_path=args.source,
            window_duration_sec=args.window_sec,
            stride_sec=args.stride_sec,
            confidence_threshold=args.threshold,
            uncertain_label=uncertain_label,
            output_video_path=args.output_video,
            output_json_path=args.output_json,
            show_window=args.show,
        )

        print("\n=== Video Prediction Summary ===")
        print(json.dumps(result.summary, indent=2))
        print("\nWindow Predictions:")
        for w in result.windows:
            print(
                f"  [Win {w.window_index:03d}] {w.start_sec:6.2f}s - {w.end_sec:6.2f}s | "
                f"label={w.predicted_label:10s} (raw={w.raw_label:10s}) | "
                f"score={w.confidence:.4f} | latency={w.inference_latency_ms:.1f}ms"
            )
        if result.output_video_path:
            print(f"\nExported overlay video: {result.output_video_path}")
        if result.output_json_path:
            print(f"Exported JSON report  : {result.output_json_path}")
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Video prediction failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
