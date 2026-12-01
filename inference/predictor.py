"""Offline video file behavior prediction with sliding windows, calibration, ROI tracking, & accelerators."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.config import AppConfig, DetectionTrackingConfig
from core.constants import DEFAULT_UNCERTAIN_LABEL, PRIVACY_AND_SAFETY_NOTICE
from core.exceptions import InferenceError
from core.logging import get_logger
from data.video_io import iter_sliding_window_clips, probe_video
from inference.accelerators import BaseInferenceRunner, PyTorchBehaviorRunner, create_inference_runner
from inference.postprocess import (
    WindowPrediction,
    apply_confidence_threshold,
    suppress_label_probability,
)
from tracking.roi import InteractionROICropper, draw_tracking_overlay
from utils.io import save_json_atomic

logger = get_logger(__name__)


@dataclass
class VideoPredictionResult:
    """Complete video prediction payload with window breakdown, optional ROI detections, and summary."""

    source_video: str
    checkpoint_path: str
    device: str
    duration_sec: float
    fps: float
    window_duration_sec: float
    stride_sec: float
    confidence_threshold: float
    windows: list[WindowPrediction]
    summary: dict[str, Any]
    backend: str = "pytorch"
    temperature: float = 1.0
    roi_tracking_enabled: bool = False
    window_roi_details: list[dict[str, Any]] = field(default_factory=list)
    output_video_path: Path | None = None
    output_json_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_video": self.source_video,
            "checkpoint_path": self.checkpoint_path,
            "backend": self.backend,
            "device": self.device,
            "temperature": self.temperature,
            "roi_tracking_enabled": self.roi_tracking_enabled,
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "window_duration_sec": self.window_duration_sec,
            "stride_sec": self.stride_sec,
            "confidence_threshold": self.confidence_threshold,
            "notice": PRIVACY_AND_SAFETY_NOTICE,
            "summary": self.summary,
            "windows": [w.to_dict() for w in self.windows],
            "window_roi_details": self.window_roi_details,
        }


class VideoPredictor:
    """Predict human behaviors on recorded videos using PyTorch, ONNX CUDA/CPU, or TensorRT.

    Optionally integrates YOLO + ByteTrack interaction cluster ROI cropping and
    automatically applies checkpoint Temperature Scaling calibration.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda",
        amp_enabled: bool = True,
        config: AppConfig | None = None,
        backend: str = "pytorch",
        onnx_path: str | Path | None = None,
        tensorrt_engine_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        runner: BaseInferenceRunner | None = None,
        roi_cropper: InteractionROICropper | None = None,
        detection_config: DetectionTrackingConfig | None = None,
        alert_class: str = "fighting",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else Path(onnx_path or "")
        self.config = config
        self.alert_class = alert_class

        if runner is not None:
            self.runner = runner
        else:
            self.runner = create_inference_runner(
                backend=backend,
                checkpoint_path=checkpoint_path,
                onnx_path=onnx_path,
                tensorrt_engine_path=tensorrt_engine_path,
                metadata_path=metadata_path,
                device=device,
                amp_enabled=amp_enabled,
            )

        # Preserve Phase 1 attribute compatibility when PyTorch runner is active
        self.bundle = self.runner.bundle if isinstance(self.runner, PyTorchBehaviorRunner) else None
        self.device = self.runner.device if isinstance(self.runner, PyTorchBehaviorRunner) else self.runner.device_label

        self.roi_cropper = roi_cropper
        if self.roi_cropper is None and detection_config is not None and detection_config.enabled:
            self.roi_cropper = InteractionROICropper(config=detection_config)

        logger.info(
            "VideoPredictor ready | backend=%s | arch=%s | device=%s | classes=%s | T=%.4f | roi_tracking=%s",
            self.runner.backend_name,
            self.runner.architecture_name,
            self.runner.device_label,
            self.runner.class_mapping.classes,
            self.runner.temperature,
            self.roi_cropper is not None,
        )

    def predict_clip_array(
        self,
        clip_rgb: np.ndarray,
        confidence_threshold: float = 0.65,
        uncertain_label: str = DEFAULT_UNCERTAIN_LABEL,
    ) -> tuple[str, str, float, bool, dict[str, float], float]:
        """Run calibrated inference on a single RGB clip [T, H, W, 3] -> prediction + latency_ms."""
        tensor = self.runner.preprocessor(clip_rgb).unsqueeze(0).numpy()
        t0 = time.perf_counter()
        probs = self.runner.predict_proba(tensor)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_lbl, raw_lbl, conf, is_unc, prob_dict = apply_confidence_threshold(
            probs=probs,
            classes=self.runner.class_mapping.classes,
            threshold=confidence_threshold,
            uncertain_label=uncertain_label,
        )
        return pred_lbl, raw_lbl, conf, is_unc, prob_dict, latency_ms

    def _predict_clip_with_roi(
        self,
        clip_rgb: np.ndarray,
        confidence_threshold: float,
        uncertain_label: str,
    ) -> tuple[str, str, float, bool, dict[str, float], float, list[dict[str, Any]]]:
        assert self.roi_cropper is not None
        rois, _ = self.roi_cropper.extract_clip_rois(clip_rgb, reset_tracker=True)

        batch_tensors = np.stack(
            [self.runner.preprocessor(roi.clip_rgb).numpy() for roi in rois], axis=0
        )
        t0 = time.perf_counter()
        batch_probs = self.runner.predict_proba(batch_tensors)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        roi_preds: list[dict[str, Any]] = []
        classes = self.runner.class_mapping.classes
        for roi, probs in zip(rois, batch_probs):
            eff_probs = (
                suppress_label_probability(probs, classes, "fighting", "normal")
                if (roi.is_full_frame_fallback or roi.num_persons < 2)
                else probs
            )
            p_lbl, r_lbl, conf, is_unc, p_dict = apply_confidence_threshold(
                probs=eff_probs,
                classes=classes,
                threshold=confidence_threshold,
                uncertain_label=uncertain_label,
            )
            roi_preds.append(
                {
                    **roi.to_metadata(),
                    "predicted_label": p_lbl,
                    "raw_label": r_lbl,
                    "confidence": round(conf, 6),
                    "is_uncertain": is_unc,
                    "probabilities": p_dict,
                }
            )

        # Aggregate window-level decision: prioritize highest-confidence alert ROI if any triggered
        alert_rois = [r for r in roi_preds if r["predicted_label"] == self.alert_class]
        if alert_rois:
            chosen = max(alert_rois, key=lambda r: float(r["confidence"]))
        else:
            chosen = max(roi_preds, key=lambda r: float(r["confidence"]))

        return (
            str(chosen["predicted_label"]),
            str(chosen["raw_label"]),
            float(chosen["confidence"]),
            bool(chosen["is_uncertain"]),
            dict(chosen["probabilities"]),
            latency_ms,
            roi_preds,
        )

    def predict_video(
        self,
        video_path: str | Path,
        window_duration_sec: float | None = None,
        stride_sec: float | None = None,
        confidence_threshold: float | None = None,
        uncertain_label: str = DEFAULT_UNCERTAIN_LABEL,
        output_video_path: str | Path | None = None,
        output_json_path: str | Path | None = None,
        show_window: bool = False,
    ) -> VideoPredictionResult:
        """Analyze a video file with sliding windows, optionally exporting overlay MP4 & JSON."""
        src = Path(video_path)
        meta = probe_video(src)
        if not meta.readable:
            raise InferenceError(f"Cannot read input video '{src}': {meta.error}")

        prep = self.runner.preprocessor.preprocessing
        win_sec = (
            float(window_duration_sec)
            if window_duration_sec is not None
            else (self.config.inference.window_duration_sec if self.config else prep.clip_duration_sec)
        )
        str_sec = (
            float(stride_sec)
            if stride_sec is not None
            else (self.config.inference.stride_sec if self.config else max(0.5, win_sec / 2.0))
        )
        # Honor calibrated threshold automatically when user didn't pass an explicit override
        if confidence_threshold is not None:
            conf_thresh = float(confidence_threshold)
        elif self.runner.recommended_threshold is not None:
            conf_thresh = float(self.runner.recommended_threshold)
        elif self.config is not None:
            conf_thresh = float(self.config.inference.confidence_threshold)
        else:
            conf_thresh = 0.65

        windows_out: list[WindowPrediction] = []
        roi_details_out: list[dict[str, Any]] = []

        for win_idx, start_sec, end_sec, clip_rgb in iter_sliding_window_clips(
            video_path=src,
            window_duration_sec=win_sec,
            stride_sec=str_sec,
            num_frames=prep.num_frames,
            pad_mode=prep.pad_mode,
        ):
            if self.roi_cropper is not None:
                pred_lbl, raw_lbl, conf, is_unc, prob_dict, latency_ms, roi_preds = self._predict_clip_with_roi(
                    clip_rgb=clip_rgb,
                    confidence_threshold=conf_thresh,
                    uncertain_label=uncertain_label,
                )
                roi_details_out.append(
                    {
                        "window_index": win_idx,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "rois": roi_preds,
                    }
                )
            else:
                pred_lbl, raw_lbl, conf, is_unc, prob_dict, latency_ms = self.predict_clip_array(
                    clip_rgb=clip_rgb,
                    confidence_threshold=conf_thresh,
                    uncertain_label=uncertain_label,
                )

            windows_out.append(
                WindowPrediction(
                    window_index=win_idx,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    predicted_label=pred_lbl,
                    raw_label=raw_lbl,
                    confidence=round(conf, 6),
                    is_uncertain=is_unc,
                    probabilities=prob_dict,
                    inference_latency_ms=round(latency_ms, 3),
                )
            )

        if not windows_out:
            raise InferenceError(f"No sliding windows were produced for video '{src}'.")

        label_counts = Counter(w.predicted_label for w in windows_out)
        dominant_label = label_counts.most_common(1)[0][0]
        latencies = [w.inference_latency_ms for w in windows_out]
        avg_probs = {
            cls_name: round(float(np.mean([w.probabilities[cls_name] for w in windows_out])), 6)
            for cls_name in self.runner.class_mapping.classes
        }

        summary = {
            "total_windows": len(windows_out),
            "dominant_predicted_label": dominant_label,
            "label_window_counts": dict(label_counts),
            "uncertain_windows": sum(1 for w in windows_out if w.is_uncertain),
            "mean_probabilities": avg_probs,
            "mean_inference_latency_ms": round(float(np.mean(latencies)), 3),
            "max_inference_latency_ms": round(float(np.max(latencies)), 3),
            "backend": self.runner.backend_name,
            "temperature_applied": self.runner.temperature,
            "roi_tracking_enabled": self.roi_cropper is not None,
            "confidence_interpretation": (
                "Confidence values are temperature-scaled softmax probabilities, "
                "not guaranteed real-world accuracy."
            ),
        }

        saved_video: Path | None = None
        if output_video_path is not None or show_window:
            saved_video = self._render_overlay_video(
                source_path=src,
                windows=windows_out,
                roi_details=roi_details_out,
                output_video_path=Path(output_video_path) if output_video_path is not None else None,
                show_window=show_window,
            )

        result = VideoPredictionResult(
            source_video=str(src.resolve()),
            checkpoint_path=str(self.checkpoint_path.resolve()) if self.checkpoint_path.exists() else str(self.checkpoint_path),
            device=self.runner.device_label,
            backend=self.runner.backend_name,
            temperature=self.runner.temperature,
            roi_tracking_enabled=self.roi_cropper is not None,
            duration_sec=meta.duration_sec,
            fps=meta.fps,
            window_duration_sec=win_sec,
            stride_sec=str_sec,
            confidence_threshold=conf_thresh,
            windows=windows_out,
            summary=summary,
            window_roi_details=roi_details_out,
            output_video_path=saved_video,
            output_json_path=None,
        )

        if output_json_path is not None:
            result.output_json_path = save_json_atomic(result.to_dict(), output_json_path)

        return result

    def _render_overlay_video(
        self,
        source_path: Path,
        windows: list[WindowPrediction],
        roi_details: list[dict[str, Any]],
        output_video_path: Path | None,
        show_window: bool,
    ) -> Path | None:
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise InferenceError(f"Failed to reopen video for overlay rendering: '{source_path}'")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        writer = None
        if output_video_path is not None:
            output_video_path.parent.mkdir(parents=True, exist_ok=True)
            for code in ("mp4v", "MJPG", "XVID"):
                candidate = cv2.VideoWriter(
                    str(output_video_path),
                    cv2.VideoWriter_fourcc(*code),
                    fps,
                    (width, height),
                )
                if candidate.isOpened():
                    writer = candidate
                    break
                candidate.release()
            if writer is None:
                cap.release()
                raise InferenceError(f"Failed to create VideoWriter for '{output_video_path}'.")

        roi_by_idx = {d["window_index"]: d["rois"] for d in roi_details}
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                cur_sec = frame_idx / fps
                active = self._find_window_for_time(windows, cur_sec)
                annotated = frame
                if active.window_index in roi_by_idx:
                    annotated = draw_tracking_overlay(annotated, roi_annotations=roi_by_idx[active.window_index])
                annotated = self._draw_overlay(annotated, active, cur_sec)
                if writer is not None:
                    writer.write(annotated)
                if show_window:
                    cv2.imshow("AI Behavior Detection - Video Prediction", annotated)
                    if (cv2.waitKey(max(1, int(1000 / fps))) & 0xFF) in (ord("q"), 27):
                        break
                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show_window:
                cv2.destroyAllWindows()

        return output_video_path

    @staticmethod
    def _find_window_for_time(windows: list[WindowPrediction], t_sec: float) -> WindowPrediction:
        matching = [w for w in windows if w.start_sec <= t_sec <= w.end_sec]
        if matching:
            return matching[-1]
        return min(windows, key=lambda w: abs(((w.start_sec + w.end_sec) * 0.5) - t_sec))

    @staticmethod
    def _draw_overlay(frame: np.ndarray, pred: WindowPrediction, cur_sec: float) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        banner_h = min(84, max(54, h // 5))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

        if pred.is_uncertain:
            color = (0, 215, 255)
        elif pred.predicted_label.lower() == "fighting":
            color = (40, 40, 240)
        else:
            color = (80, 220, 80)

        scale = max(0.45, min(0.75, w / 900.0))
        line1 = f"Behavior: {pred.predicted_label.upper()} | Score: {pred.confidence:.2f}"
        line2 = (
            f"Time: {cur_sec:.1f}s (Win {pred.start_sec:.1f}-{pred.end_sec:.1f}s) | "
            f"Latency: {pred.inference_latency_ms:.1f}ms | Verify by operator"
        )
        cv2.putText(canvas, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            line2,
            (10, min(banner_h - 10, 50)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.38, scale * 0.72),
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        return canvas
