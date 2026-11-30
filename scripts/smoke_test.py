"""End-to-end technical smoke test using temporary SYNTHETIC video data only.

IMPORTANT:
    This script validates technical pipeline execution (dataset prep, training,
    resume, evaluation, video prediction, realtime headless pipeline, ONNX export).
    It uses temporary synthetic videos in a scratch workspace and NEVER creates
    fake production checkpoints or claims real-world behavior recognition accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import load_config
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from data.manager import DatasetManager
from inference.onnx_exporter import ONNXExporter
from inference.predictor import VideoPredictor
from inference.realtime import RealtimeDetector
from training.engine import TrainingEngine
from training.evaluator import ModelEvaluator
from utils.synthetic import create_synthetic_dataset, create_synthetic_video

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end technical smoke test on temporary synthetic videos (CPU or CUDA)."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Target device for smoke test ('cuda' or 'cpu').",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/smoke_test.yaml",
        help="Base smoke test YAML configuration.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(level="INFO", log_to_file=False)

    try:
        with tempfile.TemporaryDirectory(prefix="behavior_smoke_") as tmp_dir:
            root = Path(tmp_dir)
            cfg = load_config(args.config)
            cfg.paths.raw_data_dir = str(root / "datasets" / "raw")
            cfg.paths.manifests_dir = str(root / "datasets" / "manifests")
            cfg.paths.checkpoints_dir = str(root / "checkpoints")
            cfg.paths.outputs_dir = str(root / "outputs")
            cfg.paths.logs_dir = str(root / "outputs" / "logs")
            cfg.paths.tensorboard_dir = str(root / "outputs" / "tensorboard")
            cfg.paths.events_dir = str(root / "outputs" / "events")
            cfg.training.device = args.device
            cfg.inference.device = args.device
            cfg.realtime.device = args.device
            cfg.training.epochs = 1
            cfg.training.smoke_test_batches = 2
            cfg.model.pretrained = False
            cfg.validate()

            logger.info("[1/7] Generating temporary synthetic videos (technical test ONLY)...")
            create_synthetic_dataset(
                raw_dir=cfg.paths.raw_data_dir,
                classes=("normal", "fighting"),
                videos_per_class=10,
                num_frames=20,
                fps=12.0,
            )

            logger.info("[2/7] Preparing dataset manifest & leakage audit...")
            manifest = DatasetManager(cfg).prepare(save=True)
            assert manifest.leakage_audit["passed"] is True

            logger.info("[3/7] Running smoke training (epoch 1) on %s...", args.device)
            engine = TrainingEngine(config=cfg, manifest=manifest, is_synthetic_run=True)
            train_sum = engine.fit(smoke_test_batches=2)
            assert train_sum.best_checkpoint_path is not None and train_sum.best_checkpoint_path.exists()
            assert train_sum.latest_checkpoint_path is not None and train_sum.latest_checkpoint_path.exists()

            logger.info("[4/7] Running resume training (epoch 2)...")
            cfg.training.epochs = 2
            resume_engine = TrainingEngine(config=cfg, manifest=manifest, is_synthetic_run=True)
            resume_sum = resume_engine.fit(
                resume_path=train_sum.latest_checkpoint_path,
                smoke_test_batches=2,
            )
            assert resume_sum.epochs_completed == 2

            logger.info("[5/7] Running evaluation on independent synthetic test split...")
            evaluator = ModelEvaluator(
                checkpoint_path=resume_sum.best_checkpoint_path,
                config=cfg,
                device_override=args.device,
            )
            eval_res = evaluator.evaluate(
                manifest=manifest,
                split="test",
                output_dir=root / "outputs" / "evaluation",
                batch_size=2,
                num_workers=0,
            )

            logger.info("[6/7] Running offline video prediction & headless realtime pipeline...")
            sample_vid = create_synthetic_video(
                root / "sample_long.mp4",
                num_frames=48,
                fps=12.0,
                pattern="fighting",
                seed=99,
            )
            predictor = VideoPredictor(
                checkpoint_path=resume_sum.best_checkpoint_path,
                device=args.device,
                config=cfg,
            )
            pred_res = predictor.predict_video(
                video_path=sample_vid,
                window_duration_sec=2.0,
                stride_sec=1.0,
                output_video_path=root / "outputs" / "overlay.mp4",
                output_json_path=root / "outputs" / "prediction.json",
            )
            assert pred_res.output_video_path and pred_res.output_video_path.exists()
            assert pred_res.output_json_path and pred_res.output_json_path.exists()

            cfg.realtime.display_window = False
            cfg.realtime.inference_interval_sec = 0.2
            cfg.realtime.clip_duration_sec = 1.0
            rt_detector = RealtimeDetector(
                checkpoint_path=resume_sum.best_checkpoint_path,
                realtime_config=cfg.realtime,
                events_dir=cfg.paths.events_dir,
                device_override=args.device,
            )
            rt_sum = rt_detector.run(
                source=str(sample_vid),
                display=False,
                max_inferences=3,
                max_duration_sec=5.0,
                pace_file_playback=False,
            )
            assert rt_sum.total_inferences >= 1

            logger.info("[7/7] Running ONNX export & ONNX Runtime numerical parity check...")
            onnx_res = ONNXExporter(resume_sum.best_checkpoint_path).export(
                output_path=root / "exported" / "smoke_r3d18.onnx",
                onnx_config=cfg.onnx,
            )
            assert onnx_res.parity_passed is True

            report = {
                "status": "PASSED",
                "disclaimer": (
                    "TECHNICAL SMOKE TEST ONLY on temporary synthetic videos. "
                    "Does NOT represent real-world fighting detection accuracy."
                ),
                "device": resume_sum.device,
                "epochs_completed": resume_sum.epochs_completed,
                "peak_vram_mb": resume_sum.peak_vram_mb,
                "eval_samples": eval_res.metrics["num_samples"],
                "video_prediction_windows": len(pred_res.windows),
                "realtime_inferences": rt_sum.total_inferences,
                "onnx_backend": onnx_res.exporter_backend,
                "onnx_parity": onnx_res.parity_results,
            }
            print("\n=== Technical Smoke Test Summary ===")
            print(json.dumps(report, indent=2))
            return 0
    except BehaviorDetectionError as exc:
        logger.error("Smoke test failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
