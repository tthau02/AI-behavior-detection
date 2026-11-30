"""Person detection, ByteTrack multi-object tracking, and interaction ROI extraction."""

from tracking.bytetrack import ByteTracker, TrackedPerson, compute_iou_matrix
from tracking.detector import (
    BasePersonDetector,
    Detection,
    MotionPersonDetector,
    YOLOPersonDetector,
    build_person_detector,
)
from tracking.roi import InteractionROI, InteractionROICropper, draw_tracking_overlay

__all__ = [
    "BasePersonDetector",
    "ByteTracker",
    "Detection",
    "InteractionROI",
    "InteractionROICropper",
    "MotionPersonDetector",
    "TrackedPerson",
    "YOLOPersonDetector",
    "build_person_detector",
    "compute_iou_matrix",
    "draw_tracking_overlay",
]
