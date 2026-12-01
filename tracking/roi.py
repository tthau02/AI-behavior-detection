"""Interaction cluster ROI extraction & overlay visualization for wide-angle surveillance."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from core.config import DetectionTrackingConfig
from tracking.bytetrack import ByteTracker, TrackedPerson, are_boxes_interacting
from tracking.detector import BasePersonDetector, build_person_detector


@dataclass
class InteractionROI:
    """Spatio-temporally consistent clip crop enclosing a person or interacting group."""

    roi_id: int
    bbox_xyxy: tuple[int, int, int, int]
    track_ids: list[int]
    num_persons: int
    is_full_frame_fallback: bool
    clip_rgb: np.ndarray

    def to_metadata(self) -> dict[str, Any]:
        return {
            "roi_id": self.roi_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "track_ids": list(self.track_ids),
            "num_persons": self.num_persons,
            "is_full_frame_fallback": self.is_full_frame_fallback,
        }


class InteractionROICropper:
    """Detect persons, track via ByteTrack, cluster interacting groups, and crop clip ROIs.

    Solving the wide-angle camera problem:
        Instead of shrinking a 1080p distant fight down to 112x112 where people occupy
        only 10 pixels, this pipeline tracks people across the clip window, clusters
        interacting individuals, and extracts stable expanded crops [T, H_roi, W_roi, 3].
    """

    def __init__(
        self,
        config: DetectionTrackingConfig | None = None,
        detector: BasePersonDetector | None = None,
    ) -> None:
        self.config = config or DetectionTrackingConfig(enabled=True)
        self.detector = detector if detector is not None else build_person_detector(self.config)
        self.tracker = ByteTracker(
            high_thresh=self.config.tracker_high_thresh,
            low_thresh=self.config.tracker_low_thresh,
            match_iou=self.config.tracker_match_iou,
            max_age=self.config.tracker_max_age,
        )

    def reset(self) -> None:
        self.detector.reset()
        self.tracker.reset()

    def extract_clip_rois(
        self,
        clip_rgb: np.ndarray,
        reset_tracker: bool = True,
    ) -> tuple[list[InteractionROI], list[list[TrackedPerson]]]:
        """Run detection + ByteTrack across a clip [T, H, W, 3] and produce interaction ROIs."""
        if clip_rgb.ndim != 4 or clip_rgb.shape[-1] != 3:
            raise ValueError(f"Expected clip [T, H, W, 3], got shape {tuple(clip_rgb.shape)}.")

        if reset_tracker:
            self.reset()

        _, frame_h, frame_w, _ = clip_rgb.shape
        per_frame_tracks: list[list[TrackedPerson]] = []
        track_envelopes: dict[int, list[float]] = {}
        stride = max(1, int(self.config.detect_stride))
        num_frames = len(clip_rgb)
        last_tracks: list[TrackedPerson] = []

        for idx, frame in enumerate(clip_rgb):
            run_det = (stride == 1) or (idx % stride == 0) or (idx == num_frames - 1)
            if run_det:
                dets = self.detector.detect(frame)
                tracks = self.tracker.update(dets)
                last_tracks = tracks
            else:
                tracks = last_tracks
            per_frame_tracks.append(tracks)
            for trk in tracks:
                if trk.track_id not in track_envelopes:
                    track_envelopes[trk.track_id] = [trk.x1, trk.y1, trk.x2, trk.y2]
                else:
                    env = track_envelopes[trk.track_id]
                    env[0] = min(env[0], trk.x1)
                    env[1] = min(env[1], trk.y1)
                    env[2] = max(env[2], trk.x2)
                    env[3] = max(env[3], trk.y2)

        return self.build_rois_from_envelopes(clip_rgb, track_envelopes), per_frame_tracks

    def build_rois_from_envelopes(
        self,
        clip_rgb: np.ndarray,
        track_envelopes: dict[int, list[float]],
    ) -> list[InteractionROI]:
        """Build clustered & expanded InteractionROI crops from pre-computed track envelopes."""
        if clip_rgb.ndim != 4 or clip_rgb.shape[-1] != 3:
            raise ValueError(f"Expected clip [T, H, W, 3], got shape {tuple(clip_rgb.shape)}.")

        _, frame_h, frame_w, _ = clip_rgb.shape
        if not track_envelopes:
            fallback = InteractionROI(
                roi_id=0,
                bbox_xyxy=(0, 0, frame_w, frame_h),
                track_ids=[],
                num_persons=0,
                is_full_frame_fallback=True,
                clip_rgb=clip_rgb,
            )
            return [fallback]

        # Cluster spatially proximal / overlapping tracks via connected components
        track_ids = sorted(track_envelopes.keys())
        boxes = np.array([track_envelopes[tid] for tid in track_ids], dtype=np.float32)
        clusters = self._cluster_tracks(track_ids, boxes)

        rois: list[InteractionROI] = []
        for cluster_tids in clusters:
            if len(cluster_tids) < self.config.min_cluster_persons:
                continue
            member_boxes = np.array([track_envelopes[tid] for tid in cluster_tids], dtype=np.float32)
            union_box = (
                float(member_boxes[:, 0].min()),
                float(member_boxes[:, 1].min()),
                float(member_boxes[:, 2].max()),
                float(member_boxes[:, 3].max()),
            )
            crop_box = self._expand_and_clamp_box(
                union_box,
                frame_w=frame_w,
                frame_h=frame_h,
                expand_ratio=self.config.interaction_expand_ratio,
                min_size=self.config.min_roi_size,
            )
            x1, y1, x2, y2 = crop_box
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue
            cropped_clip = np.ascontiguousarray(clip_rgb[:, y1:y2, x1:x2, :])
            rois.append(
                InteractionROI(
                    roi_id=len(rois),
                    bbox_xyxy=crop_box,
                    track_ids=cluster_tids,
                    num_persons=len(cluster_tids),
                    is_full_frame_fallback=False,
                    clip_rgb=cropped_clip,
                )
            )

        if not rois:
            fallback = InteractionROI(
                roi_id=0,
                bbox_xyxy=(0, 0, frame_w, frame_h),
                track_ids=track_ids,
                num_persons=len(track_ids),
                is_full_frame_fallback=True,
                clip_rgb=clip_rgb,
            )
            return [fallback]

        # Prioritize multi-person interaction clusters first, then larger foreground regions
        rois.sort(
            key=lambda r: (
                r.num_persons,
                (r.bbox_xyxy[2] - r.bbox_xyxy[0]) * (r.bbox_xyxy[3] - r.bbox_xyxy[1]),
            ),
            reverse=True,
        )
        capped = rois[: self.config.max_rois_per_window]
        for idx, roi in enumerate(capped):
            roi.roi_id = idx
        return capped

    def _cluster_tracks(self, track_ids: list[int], boxes: np.ndarray) -> list[list[int]]:
        n = len(track_ids)
        if n <= 1:
            return [list(track_ids)]

        adj: dict[int, list[int]] = defaultdict(list)
        dist_ratio = float(self.config.interaction_distance_ratio)
        for i in range(n):
            for j in range(i + 1, n):
                if are_boxes_interacting(boxes[i], boxes[j], distance_ratio=dist_ratio):
                    adj[i].append(j)
                    adj[j].append(i)

        visited: set[int] = set()
        clusters: list[list[int]] = []
        for i in range(n):
            if i in visited:
                continue
            comp: list[int] = []
            stack = [i]
            visited.add(i)
            while stack:
                node = stack.pop()
                comp.append(track_ids[node])
                for nxt in adj[node]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            clusters.append(sorted(comp))
        return clusters

    @staticmethod
    def _expand_and_clamp_box(
        box: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        expand_ratio: float,
        min_size: int,
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        # Expand box while avoiding over-wide square inflation for narrow edge-of-frame boxes
        side = max(w, h, float(min_size)) * (1.0 + max(0.0, expand_ratio))
        max_skinny_w = max(w * 2.4, float(min_size) * (1.0 + max(0.0, expand_ratio)))
        crop_w = min(
            float(frame_w),
            max(w * (1.0 + expand_ratio), min(side, max_skinny_w)),
        )
        crop_h = min(float(frame_h), max(h * (1.0 + expand_ratio), min(side, float(frame_h))))

        nx1 = int(round(max(0.0, cx - 0.5 * crop_w)))
        ny1 = int(round(max(0.0, cy - 0.5 * crop_h)))
        nx2 = int(round(min(float(frame_w), nx1 + crop_w)))
        ny2 = int(round(min(float(frame_h), ny1 + crop_h)))
        # Shift back if clamped at right/bottom edge
        nx1 = max(0, nx2 - int(round(crop_w)))
        ny1 = max(0, ny2 - int(round(crop_h)))
        return (nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2))


def draw_tracking_overlay(
    frame_bgr: np.ndarray,
    tracks: Sequence[TrackedPerson] = (),
    roi_annotations: Sequence[dict[str, Any]] = (),
) -> np.ndarray:
    """Draw anonymous person track boxes and interaction cluster ROI predictions."""
    canvas = frame_bgr.copy()
    for trk in tracks:
        p1 = (int(round(trk.x1)), int(round(trk.y1)))
        p2 = (int(round(trk.x2)), int(round(trk.y2)))
        cv2.rectangle(canvas, p1, p2, (255, 190, 40), 1)
        cv2.putText(
            canvas,
            f"Person #{trk.track_id}",
            (p1[0], max(14, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 220, 120),
            1,
            cv2.LINE_AA,
        )

    for ann in roi_annotations:
        if ann.get("is_full_frame_fallback"):
            continue
        x1, y1, x2, y2 = [int(v) for v in ann["bbox_xyxy"]]
        label = str(ann.get("predicted_label", "uncertain"))
        conf = float(ann.get("confidence", 0.0))
        color = (40, 40, 240) if label.lower() == "fighting" else (
            (0, 215, 255) if ann.get("is_uncertain") else (60, 220, 60)
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"ROI#{ann.get('roi_id', 0)} {label.upper()} ({conf:.2f})",
            (x1 + 2, max(18, y1 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas
