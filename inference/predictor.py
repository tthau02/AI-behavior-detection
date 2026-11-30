"""Offline video file behavior prediction using sliding windows, overlay export, and JSON output."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from core.config import AppConfig
from core.constants import DEFAULT_UNCERTAIN_LABEL, PRIVACY_AND_SAFETY_NOTICE
from core.device import amp_autocast, resolve_device
from core.exceptions import InferenceError
from core.logging import get_logger
from data.video_io import iter_sliding_window_clips, probe_video
from inference.postprocess import WindowPrediction, apply_confidence_threshold
from models.checkpoint import load_model_for_inference
from utils.io import save_json_atomic

logger = get_logger(__name__)


@dataclass
class VideoPredictionResult:
    """Complete video prediction payload with window breakdown and summary."""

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
    output_video_path: Path | None = None
    output_json_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_video": self.source_video,
            "checkpoint_path": self.checkpoint_path,
            "device": self.device,
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "window_duration_sec": self.window_duration_sec,
            "stride_sec": self.stride_sec,
            "confidence_threshold": self.confidence_threshold,
            "notice": PRIVACY_AND_SAFETY_NOTICE,
            "summary": self.summary,
            "windows": [w.to_dict() for w in self.windows],
        }


class VideoPredictor:
    """Predict human behaviors on recorded video files using exact training preprocessing."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cuda",
        amp_enabled: bool = True,
        config: AppConfig | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = resolve_device(device)
        self.amp_enabled = bool(amp_enabled)
        self.config = config
        self.bundle = load_model_for_inference(self.checkpoint_path, device=self.device)
        logger.info(
            "Loaded offline model '%s' on %s with classes=%s",
            self.bundle.model.architecture_name,
            self.device,
            self.bundle.class_mapping.classes,
        )

    def predict_clip_array(
        self,
        clip_rgb: np.ndarray,
        confidence_threshold: float = 0.65,
        uncertain_label: str = DEFAULT_UNCERTAIN_LABEL,
    ) -> tuple[str, str, float, bool, dict[str, float], float]:
        """Run inference on a single RGB clip [T, H, W, 3] and return prediction + latency_ms."""
        tensor = self.bundle.preprocessor(clip_rgb).unsqueeze(0)
        non_blocking = self.device.type == "cuda"
        tensor = tensor.to(self.device, non_blocking=non_blocking)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        with torch.inference_mode():
            with amp_autocast(device=self.device, enabled=self.amp_enabled, dtype_name="float16"):
                logits = self.bundle.model(tensor)
                probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_lbl, raw_lbl, conf, is_unc, prob_dict = apply_confidence_threshold(
            probs=probs,
            classes=self.bundle.class_mapping.classes,
            threshold=confidence_threshold,
            uncertain_label=uncertain_label,
        )
        return pred_lbl, raw_lbl, conf, is_unc, prob_dict, latency_ms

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

        prep = self.bundle.preprocessor.preprocessing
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
        conf_thresh = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else (self.config.inference.confidence_threshold if self.config else 0.65)
        )

        windows_out: list[WindowPrediction] = []
        for win_idx, start_sec, end_sec, clip_rgb in iter_sliding_window_clips(
            video_path=src,
            window_duration_sec=win_sec,
            stride_sec=str_sec,
            num_frames=prep.num_frames,
            pad_mode=prep.pad_mode,
        ):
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
            cls_name: round(
                float(np.mean([w.probabilities[cls_name] for w in windows_out])), 6
            )
            for cls_name in self.bundle.class_mapping.classes
        }

        summary = {
            "total_windows": len(windows_out),
            "dominant_predicted_label": dominant_label,
            "label_window_counts": dict(label_counts),
            "uncertain_windows": sum(1 for w in windows_out if w.is_uncertain),
            "mean_probabilities": avg_probs,
            "mean_inference_latency_ms": round(float(np.mean(latencies)), 3),
            "max_inference_latency_ms": round(float(np.max(latencies)), 3),
            "confidence_interpretation": (
                "Confidence values are model softmax scores, not calibrated real-world accuracy."
            ),
        }

        saved_video: Path | None = None
        if output_video_path is not None or show_window:
            saved_video = self._render_overlay_video(
                source_path=src,
                windows=windows_out,
                output_video_path=Path(output_video_path) if output_video_path is not None else None,
                show_window=show_window,
            )

        result = VideoPredictionResult(
            source_video=str(src.resolve()),
            checkpoint_path=str(self.checkpoint_path.resolve()),
            device=str(self.device),
            duration_sec=meta.duration_sec,
            fps=meta.fps,
            window_duration_sec=win_sec,
            stride_sec=str_sec,
            confidence_threshold=conf_thresh,
            windows=windows_out,
            summary=summary,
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

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                cur_sec = frame_idx / fps
                active = self._find_window_for_time(windows, cur_sec)
                annotated = self._draw_overlay(frame, active, cur_sec)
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
            color = (0, 215, 255)  # Amber
        elif pred.predicted_label.lower() == "fighting":
            color = (40, 40, 240)  # Red
        else:
            color = (80, 220, 80)  # Green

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
