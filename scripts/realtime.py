"""CLI tool for realtime behavior detection on webcam, local stream, or IP RTSP camera."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import RealtimeConfig, load_config
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from inference.realtime import RealtimeDetector

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run realtime behavior detection on webcam (0), video file, or RTSP stream."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to local trained checkpoint (.pth) when using pytorch backend.",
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
        help="Enable YOLO + ByteTrack interaction ROI cropping.",
    )
    parser.add_argument(
        "--nvdec",
        action="store_true",
        help="Enable FFmpeg NVDEC hardware video decoding on RTX GPU.",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Camera index (e.g., 0), local video path, or RTSP URL (rtsp://...).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rtx3070.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run inference on ('cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Inference interval in seconds (default from config).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Confidence threshold below which state is 'uncertain'.",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=None,
        help="Number of recent windows to smooth predictions over.",
    )
    parser.add_argument(
        "--min-consecutive",
        type=int,
        default=None,
        help="Minimum consecutive alert detections required to emit an event.",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=None,
        help="Minimum cooldown in seconds between repeated alert events.",
    )
    parser.add_argument(
        "--save-clips",
        action="store_true",
        help="Save event video clips when alerts trigger.",
    )
    parser.add_argument(
        "--ffmpeg",
        action="store_true",
        help="Force OpenCV CAP_FFMPEG backend for RTSP/network streams.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV display window.",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Optional session time limit in seconds (useful for automated runs).",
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
            rt_cfg = config.realtime
            events_dir = config.paths.events_dir
        else:
            setup_logging(log_to_file=False)
            rt_cfg = RealtimeConfig()
            events_dir = "outputs/events"

        if args.interval is not None:
            rt_cfg.inference_interval_sec = args.interval
        if args.threshold is not None:
            rt_cfg.confidence_threshold = args.threshold
        if args.smoothing_window is not None:
            rt_cfg.smoothing_window = args.smoothing_window
        if args.min_consecutive is not None:
            rt_cfg.min_consecutive_detections = args.min_consecutive
        if args.cooldown is not None:
            rt_cfg.event_cooldown_sec = args.cooldown
        if args.save_clips:
            rt_cfg.save_event_clips = True
        if args.ffmpeg:
            rt_cfg.use_ffmpeg_backend = True
        if args.no_display:
            rt_cfg.display_window = False

        det_cfg = config.detection if config else None
        if args.roi_tracking:
            from core.config import DetectionTrackingConfig

            det_cfg = det_cfg or DetectionTrackingConfig()
            det_cfg.enabled = True
            if args.device is not None:
                det_cfg.device = args.device

        detector = RealtimeDetector(
            checkpoint_path=args.weights,
            realtime_config=rt_cfg,
            events_dir=events_dir,
            device_override=args.device,
            backend=args.backend,
            onnx_path=args.onnx,
            tensorrt_engine_path=args.engine,
            detection_config=det_cfg if (det_cfg and det_cfg.enabled) else None,
            nvdec_enabled=args.nvdec or (config.acceleration.nvdec_enabled if config else False),
        )
        summary = detector.run(
            source=args.source,
            display=not args.no_display and rt_cfg.display_window,
            max_duration_sec=args.max_duration,
            save_event_clips=rt_cfg.save_event_clips,
        )

        print("\n=== Realtime Inference Session Summary ===")
        print(
            json.dumps(
                {
                    "source": summary.source,
                    "device": summary.device,
                    "duration_sec": summary.duration_sec,
                    "total_inferences": summary.total_inferences,
                    "events_triggered": summary.events_triggered,
                    "avg_inference_latency_ms": summary.avg_inference_latency_ms,
                    "avg_camera_fps": summary.avg_camera_fps,
                    "reconnect_count": summary.reconnect_count,
                    "events_log_path": str(summary.events_log_path) if summary.events_log_path else None,
                },
                indent=2,
            )
        )
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Realtime inference failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
