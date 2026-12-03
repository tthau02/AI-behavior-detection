"""Privacy-preserving person detection backends (YOLO + offline motion fallback).

Strictly detects generic 'person' bounding boxes only — NEVER face recognition or identity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
from typing import Any, Sequence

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


class BasePersonVerifier(ABC):
    """Secondary multi-class verifier confirming a candidate box is a real person, not an object."""

    @abstractmethod
    def verify_person(
        self,
        frame_rgb: np.ndarray,
        bbox_norm: tuple[float, float, float, float],
        *,
        min_person_conf: float | None = None,
    ) -> bool:
        """Return True when the candidate box is confirmed as a real person."""


def is_plausible_pose_person(
    y1: float,
    frame_h: int,
    conf: float,
    keypoints: Sequence[Sequence[float]] | None,
    *,
    min_unverified_conf: float = 0.48,
    min_head_conf: float = 0.55,
    min_valid_kpts: int = 6,
) -> bool:
    """Reject low-confidence 1-class pose hallucinations (e.g. chairs with jackets) lacking human head/body cues."""
    if keypoints is None or len(keypoints) < 17:
        return True
    if float(conf) >= float(min_unverified_conf):
        return True
    if frame_h > 0 and (float(y1) / float(frame_h)) <= 0.03:
        return True
    head_max = max(float(pt[2]) for pt in keypoints[:5] if len(pt) >= 3)
    valid_kpts = sum(1 for pt in keypoints if len(pt) >= 3 and float(pt[2]) >= 0.50)
    return head_max >= float(min_head_conf) and valid_kpts >= int(min_valid_kpts)


class YOLOPersonDetector(BasePersonDetector):
    """Ultralytics YOLO person detector filtering strictly for COCO class 0 (person)."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str = "cuda",
        pose_filter_enabled: bool = True,
        pose_min_unverified_conf: float = 0.48,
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
        self.pose_filter_enabled = bool(pose_filter_enabled)
        self.pose_min_unverified_conf = float(pose_min_unverified_conf)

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

        frame_h = int(frame_rgb.shape[0])
        for idx, (box, conf) in enumerate(zip(xyxy, confs)):
            kpts: tuple[tuple[float, float, float], ...] | None = None
            if kpts_data is not None:
                kpts = tuple(
                    (float(pt[0]), float(pt[1]), float(pt[2]) if len(pt) > 2 else 1.0)
                    for pt in kpts_data[idx]
                )
            if self.pose_filter_enabled and not is_plausible_pose_person(
                float(box[1]),
                frame_h,
                float(conf),
                kpts,
                min_unverified_conf=self.pose_min_unverified_conf,
            ):
                continue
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


class YOLOPersonVerifier(BasePersonVerifier):
    """Multi-class COCO detector confirming candidate warning-zone crops are people, not chairs/objects."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        min_person_conf: float = 0.25,
        imgsz: int = 320,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise TrackingError(
                "YOLOPersonVerifier requires 'ultralytics'."
            ) from exc

        resolved = resolve_device(device)
        self.device_str = str(resolved)
        self.model_path = str(model_path)
        self.min_person_conf = float(min_person_conf)
        self.imgsz = max(160, int(imgsz))
        self._lock = threading.Lock()
        try:
            self.model = YOLO(self.model_path)
        except Exception as exc:
            raise TrackingError(f"Failed loading YOLO verifier '{self.model_path}': {exc}") from exc
        logger.info(
            "Initialized YOLOPersonVerifier('%s') on %s (min_person_conf=%.2f, imgsz=%d).",
            self.model_path,
            self.device_str,
            self.min_person_conf,
            self.imgsz,
        )

    def verify_person(
        self,
        frame_rgb: np.ndarray,
        bbox_norm: tuple[float, float, float, float],
        *,
        min_person_conf: float | None = None,
    ) -> bool:
        frame_h, frame_w = frame_rgb.shape[:2]
        if frame_h < 8 or frame_w < 8:
            return True
        tx1 = max(0.0, min(float(frame_w), float(bbox_norm[0]) * frame_w))
        ty1 = max(0.0, min(float(frame_h), float(bbox_norm[1]) * frame_h))
        tx2 = max(0.0, min(float(frame_w), float(bbox_norm[2]) * frame_w))
        ty2 = max(0.0, min(float(frame_h), float(bbox_norm[3]) * frame_h))
        bw = tx2 - tx1
        bh = ty2 - ty1
        if bw < 2.0 or bh < 2.0:
            return False

        cx1 = max(0, int(round(tx1 - 0.8 * bw)))
        cy1 = max(0, int(round(ty1 - 0.6 * bh)))
        cx2 = min(frame_w, int(round(tx2 + 0.8 * bw)))
        cy2 = min(frame_h, int(round(ty2 + 0.6 * bh)))
        if (cx2 - cx1) < 8 or (cy2 - cy1) < 8:
            return False

        crop_bgr = cv2.cvtColor(frame_rgb[cy1:cy2, cx1:cx2], cv2.COLOR_RGB2BGR)
        with self._lock:
            results = self.model.predict(
                source=crop_bgr,
                conf=0.15,
                iou=0.50,
                imgsz=self.imgsz,
                device=self.device_str,
                verbose=False,
            )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return False

        boxes = results[0].boxes
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        cls_ids = boxes.cls.detach().cpu().numpy()

        rx1, ry1, rx2, ry2 = tx1 - cx1, ty1 - cy1, tx2 - cx1, ty2 - cy1
        cand_area = max(1.0, (rx2 - rx1) * (ry2 - ry1))
        cand_cx, cand_cy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
        best_person = 0.0
        best_other = 0.0

        for bx, conf_val, cls_val in zip(xyxy, confs, cls_ids):
            bx1, by1, bx2, by2 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
            ix1 = max(rx1, bx1)
            iy1 = max(ry1, by1)
            ix2 = min(rx2, bx2)
            iy2 = min(ry2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            box_area = max(1.0, (bx2 - bx1) * (by2 - by1))
            iou = inter / max(1.0, cand_area + box_area - inter)
            c_float = float(conf_val)
            if int(cls_val) == 0:
                center_inside = (bx1 <= cand_cx <= bx2) and (by1 <= cand_cy <= by2)
                if iou >= 0.20 or (center_inside and (inter / cand_area) >= 0.35):
                    best_person = max(best_person, c_float)
            elif iou >= 0.35:
                best_other = max(best_other, c_float)

        threshold = self.min_person_conf if min_person_conf is None else float(min_person_conf)
        return best_person >= threshold and best_other <= best_person


def build_person_detector(config: DetectionTrackingConfig) -> BasePersonDetector:
    """Create configured person detector backend."""
    if config.detector_backend == "yolo":
        return YOLOPersonDetector(
            model_path=config.yolo_model,
            conf_threshold=config.person_conf_threshold,
            iou_threshold=config.person_iou_threshold,
            device=config.device,
            pose_filter_enabled=config.pose_filter_enabled,
            pose_min_unverified_conf=config.pose_min_unverified_conf,
        )
    if config.detector_backend == "motion_fallback":
        return MotionPersonDetector(conf_threshold=min(0.25, config.person_conf_threshold))
    raise TrackingError(f"Unsupported detector_backend: '{config.detector_backend}'.")


def build_person_verifier(
    model_path: str | None,
    *,
    device: str = "cpu",
    min_person_conf: float = 0.25,
) -> BasePersonVerifier | None:
    """Build optional multi-class COCO person verifier if local weights exist."""
    if not model_path or not str(model_path).strip():
        return None
    raw_path = Path(str(model_path).strip())
    candidate = raw_path
    if not candidate.is_file() and not candidate.is_absolute():
        project_root = Path(__file__).resolve().parent.parent
        alt = project_root / raw_path
        if alt.is_file():
            candidate = alt
    if not candidate.is_file():
        logger.warning(
            "Warning-zone verifier weights '%s' not found locally; skipping multi-class person verifier.",
            model_path,
        )
        return None
    return YOLOPersonVerifier(
        model_path=str(candidate),
        device=device,
        min_person_conf=min_person_conf,
    )
