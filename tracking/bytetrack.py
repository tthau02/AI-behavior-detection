"""Self-contained ByteTrack multi-object tracker (two-stage association + Kalman filter)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from tracking.detector import Detection


@dataclass(frozen=True)
class TrackedPerson:
    """Anonymous tracked person state at a frame (no identity biometrics)."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    hits: int
    time_since_update: int
    vx: float
    vy: float

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def diagonal(self) -> float:
        return float(np.hypot(self.width, self.height))

    def as_xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix [M, N] for two xyxy arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / np.maximum(union, 1e-6), 0.0).astype(np.float32)


def are_boxes_interacting(
    box_a: Sequence[float] | np.ndarray,
    box_b: Sequence[float] | np.ndarray,
    *,
    distance_ratio: float = 0.60,
    min_area_ratio: float = 0.30,
    min_height_ratio: float = 0.52,
    min_overlap_iou: float = 0.12,
) -> bool:
    """Return True only when two boxes overlap meaningfully or sit closely at compatible depth scale."""
    x1a, y1a, x2a, y2a = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    x1b, y1b, x2b, y2b = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    wa, ha = max(1.0, x2a - x1a), max(1.0, y2a - y1a)
    wb, hb = max(1.0, x2b - x1b), max(1.0, y2b - y1b)
    area_a, area_b = wa * ha, wb * hb
    h_ratio = min(ha, hb) / max(ha, hb)
    area_ratio = min(area_a, area_b) / max(area_a, area_b)

    inter_w = max(0.0, min(x2a, x2b) - max(x1a, x1b))
    inter_h = max(0.0, min(y2a, y2b) - max(y1a, y1b))
    inter = inter_w * inter_h
    iou = inter / max(area_a + area_b - inter, 1e-6)
    if iou >= min_overlap_iou:
        return h_ratio >= 0.45

    if area_ratio < min_area_ratio or h_ratio < min_height_ratio:
        return False
    if distance_ratio <= 0.0:
        return iou >= 0.04 and h_ratio >= 0.52

    acx, acy = 0.5 * (x1a + x2a), 0.5 * (y1a + y2a)
    bcx, bcy = 0.5 * (x1b + x2b), 0.5 * (y1b + y2b)
    dist = float(np.hypot(acx - bcx, acy - bcy))
    min_diag = min(float(np.hypot(wa, ha)), float(np.hypot(wb, hb)))
    return dist <= float(distance_ratio) * max(min_diag, 1.0)


def _xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0]) + 0.5 * w
    cy = float(box[1]) + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def _xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    cx, cy, a, h = float(xyah[0]), float(xyah[1]), max(0.05, float(xyah[2])), max(1.0, float(xyah[3]))
    w = a * h
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


class _KalmanTrack:
    """Constant-velocity 8D Kalman filter track for bounding box prediction."""

    def __init__(self, track_id: int, det: Detection) -> None:
        self.track_id = track_id
        self.last_detection = det
        self.confidence = float(det.confidence)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.is_lost = False

        # State: [cx, cy, a, h, vx, vy, va, vh]
        xyah = _xyxy_to_xyah(det.as_xyxy())
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = xyah

        # Transition F and measurement H matrices
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        std_pos = np.array([2.0 * xyah[3] / 20.0, 2.0 * xyah[3] / 20.0, 1e-2, 2.0 * xyah[3] / 20.0])
        std_vel = np.array([10.0 * xyah[3] / 160.0, 10.0 * xyah[3] / 160.0, 1e-5, 10.0 * xyah[3] / 160.0])
        self.P = np.diag(np.concatenate([std_pos, std_vel]) ** 2)

    def predict(self) -> np.ndarray:
        h = max(1.0, self.x[3])
        std_pos = np.array([h / 20.0, h / 20.0, 1e-2, h / 20.0])
        std_vel = np.array([h / 160.0, h / 160.0, 1e-5, h / 160.0])
        Q = np.diag(np.concatenate([std_pos, std_vel]) ** 2)

        self.x = self.F @ self.x
        self.x[3] = max(1.0, self.x[3])
        self.x[2] = max(0.05, self.x[2])
        self.P = self.F @ self.P @ self.F.T + Q
        self.age += 1
        self.time_since_update += 1
        return self.current_xyxy()

    def update(self, det: Detection) -> None:
        z = _xyxy_to_xyah(det.as_xyxy())
        h = max(1.0, self.x[3])
        R = np.diag(np.array([h / 20.0, h / 20.0, 1e-1, h / 20.0]) ** 2)

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.x[3] = max(1.0, self.x[3])
        self.x[2] = max(0.05, self.x[2])
        self.P = (np.eye(8) - K @ self.H) @ self.P

        self.last_detection = det
        self.confidence = float(det.confidence)
        self.hits += 1
        self.time_since_update = 0
        self.is_lost = False

    def current_xyxy(self) -> np.ndarray:
        return _xyah_to_xyxy(self.x[:4])

    def to_tracked_person(self) -> TrackedPerson:
        box = self.current_xyxy()
        return TrackedPerson(
            track_id=self.track_id,
            x1=float(box[0]),
            y1=float(box[1]),
            x2=float(box[2]),
            y2=float(box[3]),
            confidence=round(self.confidence, 4),
            hits=self.hits,
            time_since_update=self.time_since_update,
            vx=round(float(self.x[4]), 3),
            vy=round(float(self.x[5]), 3),
        )


def _associate_hungarian(
    tracks: Sequence[_KalmanTrack],
    detections: Sequence[Detection],
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    track_boxes = np.stack([t.current_xyxy() for t in tracks], axis=0)
    det_boxes = np.stack([d.as_xyxy() for d in detections], axis=0)
    iou_mat = compute_iou_matrix(track_boxes, det_boxes)
    cost_mat = 1.0 - iou_mat

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    matches: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_d: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if iou_mat[r, c] >= min_iou:
            matches.append((r, c))
            matched_t.add(r)
            matched_d.add(c)

    unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
    unmatched_d = [j for j in range(len(detections)) if j not in matched_d]
    return matches, unmatched_t, unmatched_d


class ByteTracker:
    """ByteTrack two-stage association multi-object tracker.

    Stage 1: Associates high-confidence detections with tracked trajectories.
    Stage 2: Associates remaining unmatched trajectories with low-confidence
             detections (key to maintaining track continuity under heavy occlusion).
    Stage 3: Re-associates previously lost tracks with leftover high-confidence detections.
    """

    def __init__(
        self,
        high_thresh: float = 0.50,
        low_thresh: float = 0.10,
        match_iou: float = 0.30,
        second_match_iou: float = 0.20,
        max_age: int = 30,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_iou = float(match_iou)
        self.second_match_iou = float(second_match_iou)
        self.max_age = max(1, int(max_age))

        self._next_id = 1
        self._active_tracks: list[_KalmanTrack] = []
        self._lost_tracks: list[_KalmanTrack] = []

    def reset(self) -> None:
        self._next_id = 1
        self._active_tracks.clear()
        self._lost_tracks.clear()

    def observed_detections(self) -> dict[int, Detection]:
        """Return the current measurements, before Kalman smoothing, for visible tracks."""
        return {track.track_id: track.last_detection for track in self._active_tracks}

    def update(self, detections: Sequence[Detection]) -> list[TrackedPerson]:
        """Advance tracker by one frame and return currently active TrackedPerson objects."""
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # Predict all active and lost tracks forward one step
        for trk in self._active_tracks:
            trk.predict()
        for trk in self._lost_tracks:
            trk.predict()

        # Stage 1: Match active tracks with high-confidence detections
        matches_1, unm_active_1, unm_high_1 = _associate_hungarian(
            self._active_tracks, high_dets, min_iou=self.match_iou
        )
        next_active: list[_KalmanTrack] = []
        for t_idx, d_idx in matches_1:
            trk = self._active_tracks[t_idx]
            trk.update(high_dets[d_idx])
            next_active.append(trk)

        # Stage 2 (ByteTrack): Recover occluded tracks using low-confidence detections
        rem_active_tracks = [self._active_tracks[i] for i in unm_active_1]
        matches_2, unm_active_2, _ = _associate_hungarian(
            rem_active_tracks, low_dets, min_iou=self.second_match_iou
        )
        for t_idx, d_idx in matches_2:
            trk = rem_active_tracks[t_idx]
            trk.update(low_dets[d_idx])
            next_active.append(trk)

        # Move still-unmatched active tracks to lost pool
        newly_lost: list[_KalmanTrack] = []
        for idx in unm_active_2:
            trk = rem_active_tracks[idx]
            trk.is_lost = True
            if trk.time_since_update <= self.max_age:
                newly_lost.append(trk)

        # Stage 3: Re-associate existing lost tracks with leftover high-confidence detections
        rem_high_dets = [high_dets[j] for j in unm_high_1]
        matches_3, unm_lost_3, unm_high_3 = _associate_hungarian(
            self._lost_tracks, rem_high_dets, min_iou=self.match_iou
        )
        for t_idx, d_idx in matches_3:
            trk = self._lost_tracks[t_idx]
            trk.update(rem_high_dets[d_idx])
            next_active.append(trk)

        # Retain non-expired lost tracks
        retained_lost: list[_KalmanTrack] = []
        for idx in unm_lost_3:
            trk = self._lost_tracks[idx]
            if trk.time_since_update <= self.max_age:
                retained_lost.append(trk)
        retained_lost.extend(newly_lost)

        # Spawn new tracks from remaining unmatched high-confidence detections
        for d_idx in unm_high_3:
            det = rem_high_dets[d_idx]
            new_trk = _KalmanTrack(track_id=self._next_id, det=det)
            self._next_id += 1
            next_active.append(new_trk)

        self._active_tracks = next_active
        self._lost_tracks = retained_lost
        return [t.to_tracked_person() for t in self._active_tracks]
