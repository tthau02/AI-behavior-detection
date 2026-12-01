"""Privacy-preserving person detection backends (YOLO + offline motion fallback).

Strictly detects generic 'person' bounding boxes only — NEVER face recognition or identity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from core.config import DetectionTrackingConfig
from core.device import resolve_device
from core.exceptions import TrackingError
from core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Detection:
    """Single anonymous person bounding box detection in pixel xyxy coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    class_name: str = "person"
    keypoints: tuple[tuple[float, float, float], ...] | None = None

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    def as_xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BasePersonDetector(ABC):
    """Abstract contract for generic person detectors."""

    @abstractmethod
    def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
        """Detect anonymous person bounding boxes on an RGB uint8 frame [H, W, 3]."""

    def reset(self) -> None:
        """Reset any stateful temporal background model (if applicable)."""


class YOLOPersonDetector(BasePersonDetector):
    """Ultralytics YOLO person detector filtering strictly for COCO class 0 (person)."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str = "cuda",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise TrackingError(
                "YOLOPersonDetector requires 'ultralytics'. Install Phase 2 dependencies: "
                "pip install -r requirements-phase2.txt"
            ) from exc

        resolved = resolve_device(device)
        self.device_str = str(resolved)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.model_path = str(model_path)

        try:
            self.model = YOLO(self.model_path)
        except Exception as exc:
            raise TrackingError(
                f"Failed loading YOLO model '{self.model_path}': {exc}"
            ) from exc
        logger.info(
            "Initialized YOLOPersonDetector('%s') on %s (conf=%.2f, iou=%.2f).",
            self.model_path,
            self.device_str,
            self.conf_threshold,
            self.iou_threshold,
        )

    def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
        # Ultralytics expects BGR numpy arrays
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[0],  # Strictly COCO 'person' only
            device=self.device_str,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        kpts_data = None
        if getattr(results[0], "keypoints", None) is not None and results[0].keypoints is not None:
            k_obj = results[0].keypoints
            if getattr(k_obj, "data", None) is not None and len(k_obj.data) == len(xyxy):
                kpts_data = k_obj.data.detach().cpu().numpy()

        for idx, (box, conf) in enumerate(zip(xyxy, confs)):
            kpts: tuple[tuple[float, float, float], ...] | None = None
            if kpts_data is not None:
                kpts = tuple(
                    (float(pt[0]), float(pt[1]), float(pt[2]) if len(pt) > 2 else 1.0)
                    for pt in kpts_data[idx]
                )
            detections.append(
                Detection(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    confidence=float(conf),
                    class_id=0,
                    class_name="person",
                    keypoints=kpts,
                )
            )
        return detections


class MotionPersonDetector(BasePersonDetector):
    """Lightweight offline OpenCV motion-region detector (zero external weight downloads).

    Useful for offline environments, synthetic pipeline testing, or low-compute edge devices.
    """

    def __init__(
        self,
        min_area: int = 250,
        diff_threshold: int = 20,
        conf_threshold: float = 0.25,
    ) -> None:
        self.min_area = int(min_area)
        self.diff_threshold = int(diff_threshold)
        self.conf_threshold = float(conf_threshold)
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None

    def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return []

        diff = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray

        _, thresh = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(thresh, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        frame_area = max(1.0, float(gray.shape[0] * gray.shape[1]))

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            # Heuristic confidence from motion intensity within bounding box
            roi_diff = diff[y : y + h, x : x + w]
            intensity = float(roi_diff.mean() / 128.0) if roi_diff.size > 0 else 0.0
            area_score = min(1.0, (area / frame_area) * 8.0)
            conf = float(np.clip(0.35 + 0.45 * intensity + 0.20 * area_score, 0.0, 0.99))
            if conf >= self.conf_threshold:
                detections.append(
                    Detection(
                        x1=float(x),
                        y1=float(y),
                        x2=float(x + w),
                        y2=float(y + h),
                        confidence=round(conf, 4),
                        class_id=0,
                        class_name="person",
                    )
                )
        return detections


def build_person_detector(config: DetectionTrackingConfig) -> BasePersonDetector:
    """Create configured person detector backend."""
    if config.detector_backend == "yolo":
        return YOLOPersonDetector(
            model_path=config.yolo_model,
            conf_threshold=config.person_conf_threshold,
            iou_threshold=config.person_iou_threshold,
            device=config.device,
        )
    if config.detector_backend == "motion_fallback":
        return MotionPersonDetector(conf_threshold=min(0.25, config.person_conf_threshold))
    raise TrackingError(f"Unsupported detector_backend: '{config.detector_backend}'.")
