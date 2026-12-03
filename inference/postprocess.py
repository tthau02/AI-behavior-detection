"""Inference post-processing: confidence thresholding, temporal smoothing, and event cooldown."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Sequence
import uuid

import numpy as np

from core.constants import DEFAULT_UNCERTAIN_LABEL, PRIVACY_AND_SAFETY_NOTICE


@dataclass
class WindowPrediction:
    """Structured prediction for a single sliding video window."""

    window_index: int
    start_sec: float
    end_sec: float
    predicted_label: str
    raw_label: str
    confidence: float
    is_uncertain: bool
    probabilities: dict[str, float]
    inference_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AlertEvent:
    """Confirmed behavior alert event emitted after consecutive detections & cooldown check."""

    event_id: str
    timestamp_iso: str
    monotonic_sec: float
    label: str
    confidence: float
    consecutive_count: int
    probabilities: dict[str, float]
    source: str
    clip_path: str | None = None
    advisory_note: str = PRIVACY_AND_SAFETY_NOTICE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def suppress_label_probability(
    probs: np.ndarray | Sequence[float],
    classes: Sequence[str],
    suppressed_label: str = "fighting",
    fallback_label: str = "normal",
) -> np.ndarray:
    """Zero out a class probability when domain prerequisites (e.g. >=2 persons) are unmet."""
    arr = np.asarray(probs, dtype=np.float64).copy()
    if suppressed_label not in classes:
        return arr
    idx = classes.index(suppressed_label)
    if arr[idx] <= 0.0:
        return arr
    arr[idx] = 0.0
    total = float(np.sum(arr))
    if total > 0.0:
        arr /= total
    elif fallback_label in classes:
        arr[classes.index(fallback_label)] = 1.0
    return arr


def apply_confidence_threshold(
    probs: np.ndarray | Sequence[float],
    classes: Sequence[str],
    threshold: float = 0.65,
    uncertain_label: str = DEFAULT_UNCERTAIN_LABEL,
) -> tuple[str, str, float, bool, dict[str, float]]:
    """Map class probabilities to (predicted_label, raw_label, confidence, is_uncertain, prob_dict).

    Note:
        Confidence is the model's softmax probability, NOT calibrated real-world accuracy.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != len(classes):
        raise ValueError(
            f"Expected 1D probability vector of length {len(classes)}, got shape {arr.shape}."
        )
    top_idx = int(np.argmax(arr))
    raw_label = str(classes[top_idx])
    confidence = float(arr[top_idx])
    is_uncertain = bool(confidence < threshold)
    predicted_label = uncertain_label if is_uncertain else raw_label
    prob_dict = {str(cls_name): round(float(arr[i]), 6) for i, cls_name in enumerate(classes)}
    return predicted_label, raw_label, confidence, is_uncertain, prob_dict


class PredictionSmoother:
    """Smooth noisy window-level predictions across consecutive inference windows.

    Supports:
        - 'prob_average': equal-weight moving average across last `window_size` windows.
        - 'ema': exponential moving average favoring recent windows for faster CPU response.
        - 'majority_vote': majority class vote across last `window_size` windows.
    """

    def __init__(
        self,
        classes: Sequence[str],
        window_size: int = 3,
        method: str = "prob_average",
        confidence_threshold: float = 0.65,
        uncertain_label: str = DEFAULT_UNCERTAIN_LABEL,
        ema_alpha: float = 0.60,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if method not in ("prob_average", "majority_vote", "ema"):
            raise ValueError(
                f"Unsupported smoothing method '{method}'. "
                "Expected 'prob_average', 'majority_vote', or 'ema'."
            )
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be in (0, 1].")
        self.classes = list(classes)
        self.window_size = int(window_size)
        self.method = method
        self.confidence_threshold = float(confidence_threshold)
        self.uncertain_label = str(uncertain_label)
        self.ema_alpha = float(ema_alpha)
        self._prob_history: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._label_history: deque[str] = deque(maxlen=self.window_size)
        self._ema_state: np.ndarray | None = None

    def reset(self) -> None:
        self._prob_history.clear()
        self._label_history.clear()
        self._ema_state = None

    def update(
        self,
        probs: np.ndarray | Sequence[float],
    ) -> tuple[str, str, float, bool, dict[str, float]]:
        arr = np.asarray(probs, dtype=np.float64)
        if arr.shape != (len(self.classes),):
            raise ValueError(
                f"Expected probability vector of shape ({len(self.classes)},), got {arr.shape}."
            )
        self._prob_history.append(arr)

        if self.method == "ema":
            if self._ema_state is None:
                self._ema_state = arr.copy()
            else:
                self._ema_state = self.ema_alpha * arr + (1.0 - self.ema_alpha) * self._ema_state
            return apply_confidence_threshold(
                probs=self._ema_state,
                classes=self.classes,
                threshold=self.confidence_threshold,
                uncertain_label=self.uncertain_label,
            )

        if self.method == "prob_average":
            mean_probs = np.mean(np.stack(list(self._prob_history), axis=0), axis=0)
            return apply_confidence_threshold(
                probs=mean_probs,
                classes=self.classes,
                threshold=self.confidence_threshold,
                uncertain_label=self.uncertain_label,
            )

        # majority_vote mode
        pred_lbl, _, _, _, _ = apply_confidence_threshold(
            probs=arr,
            classes=self.classes,
            threshold=self.confidence_threshold,
            uncertain_label=self.uncertain_label,
        )
        self._label_history.append(pred_lbl)
        mean_probs = np.mean(np.stack(list(self._prob_history), axis=0), axis=0)
        counts = Counter(self._label_history)
        top_count = max(counts.values())
        candidates = [lbl for lbl, cnt in counts.items() if cnt == top_count]

        if len(candidates) == 1:
            voted_label = candidates[0]
        else:
            # Tie-break by mean probability (preferring uncertain if tied with uncertain)
            def _tie_score(lbl: str) -> float:
                if lbl in self.classes:
                    return float(mean_probs[self.classes.index(lbl)])
                return -1.0

            voted_label = max(candidates, key=_tie_score)

        raw_idx = int(np.argmax(mean_probs))
        raw_label = self.classes[raw_idx]
        if voted_label == self.uncertain_label:
            confidence = float(mean_probs[raw_idx])
            is_uncertain = True
        else:
            confidence = float(mean_probs[self.classes.index(voted_label)])
            is_uncertain = False

        prob_dict = {
            str(cls_name): round(float(mean_probs[i]), 6)
            for i, cls_name in enumerate(self.classes)
        }
        return voted_label, raw_label, confidence, is_uncertain, prob_dict


class EventDetector:
    """Confirm alert events only after N consecutive detections and enforce per-class cooldown."""

    def __init__(
        self,
        alert_classes: Sequence[str] = ("fighting",),
        min_consecutive_detections: int = 2,
        cooldown_sec: float = 10.0,
    ) -> None:
        if min_consecutive_detections < 1:
            raise ValueError("min_consecutive_detections must be >= 1.")
        if cooldown_sec < 0:
            raise ValueError("cooldown_sec must be >= 0.")
        self.alert_classes = set(alert_classes)
        self.min_consecutive_detections = int(min_consecutive_detections)
        self.cooldown_sec = float(cooldown_sec)
        self._consecutive_counts: dict[str, int] = {}
        self._last_alert_time: dict[str, float] = {}
        self._event_seq = 0
        self._run_id = uuid.uuid4().hex[:8]

    def reset(self) -> None:
        self._consecutive_counts.clear()
        self._last_alert_time.clear()

    def current_streak(self, label: str) -> int:
        return self._consecutive_counts.get(label, 0)

    def evaluate(
        self,
        predicted_label: str,
        confidence: float,
        probabilities: dict[str, float],
        timestamp_sec: float,
        source: str,
        *,
        fast_confirm: bool = False,
    ) -> AlertEvent | None:
        # Reset streaks for all other alert classes
        for cls_name in list(self._consecutive_counts.keys()):
            if cls_name != predicted_label:
                self._consecutive_counts[cls_name] = 0

        if predicted_label not in self.alert_classes:
            return None

        streak = self._consecutive_counts.get(predicted_label, 0) + 1
        self._consecutive_counts[predicted_label] = streak

        if not fast_confirm and streak < self.min_consecutive_detections:
            return None

        last_ts = self._last_alert_time.get(predicted_label)
        if last_ts is not None and (timestamp_sec - last_ts) < self.cooldown_sec:
            return None

        self._last_alert_time[predicted_label] = float(timestamp_sec)
        self._event_seq += 1
        now_iso = datetime.now(timezone.utc).isoformat()
        event_id = f"evt_{self._run_id}_{self._event_seq:05d}_{predicted_label}"
        return AlertEvent(
            event_id=event_id,
            timestamp_iso=now_iso,
            monotonic_sec=round(float(timestamp_sec), 3),
            label=predicted_label,
            confidence=round(float(confidence), 6),
            consecutive_count=streak,
            probabilities=dict(probabilities),
            source=source,
        )
