"""Classification metrics, false-alarm analysis, and ROC-AUC calculations."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
    y_probs: np.ndarray | None = None,
    alert_class: str = "fighting",
) -> dict[str, Any]:
    """Compute comprehensive multi-class & binary classification metrics.

    Returns a JSON-serializable dictionary including:
        - accuracy, macro_precision, macro_recall, macro_f1, weighted_f1
        - per_class metrics (precision, recall, f1, support, tp, fp, fn, tn, fpr, fnr)
        - confusion_matrix (list[list[int]])
        - false_alarm_analysis (specifically highlighting alert_class false positives)
        - roc_auc (float | None) + roc_auc_note
        - classification_report_text
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    if len(y_true_arr) == 0:
        return {
            "num_samples": 0,
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "per_class": {},
            "confusion_matrix": [[0] * num_classes for _ in range(num_classes)],
            "false_alarm_analysis": {},
            "roc_auc": None,
            "roc_auc_note": "No samples evaluated.",
            "classification_report_text": "",
        }

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    total_samples = int(cm.sum())

    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls_name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total_samples - tp - fp - fn)
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        per_class[cls_name] = {
            "class_index": idx,
            "precision": float(per_p[idx]),
            "recall": float(per_r[idx]),
            "f1_score": float(per_f1[idx]),
            "support": int(per_sup[idx]),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "false_positive_rate": fpr,
            "false_negative_rate": fnr,
        }

    # Alert class false-alarm analysis (e.g., false fighting alerts)
    false_alarm_analysis: dict[str, Any] = {}
    if alert_class in per_class:
        alert_stats = per_class[alert_class]
        predicted_alerts = alert_stats["true_positives"] + alert_stats["false_positives"]
        false_discovery_rate = (
            float(alert_stats["false_positives"] / predicted_alerts)
            if predicted_alerts > 0
            else 0.0
        )
        false_alarm_analysis = {
            "alert_class": alert_class,
            "false_positives": alert_stats["false_positives"],
            "false_negatives": alert_stats["false_negatives"],
            "false_positive_rate": alert_stats["false_positive_rate"],
            "false_negative_rate": alert_stats["false_negative_rate"],
            "false_discovery_rate": false_discovery_rate,
            "total_predicted_alerts": predicted_alerts,
            "actual_alert_samples": alert_stats["support"],
        }

    # ROC-AUC calculation when probabilities are provided and class presence is valid
    roc_auc: float | None = None
    roc_auc_note = "Probabilities not provided."
    if y_probs is not None:
        probs_arr = np.asarray(y_probs, dtype=np.float64)
        unique_classes = np.unique(y_true_arr)
        if probs_arr.shape[0] != len(y_true_arr) or probs_arr.shape[1] != num_classes:
            roc_auc_note = (
                f"Probability shape mismatch: expected ({len(y_true_arr)}, {num_classes}), "
                f"got {tuple(probs_arr.shape)}."
            )
        elif num_classes == 2:
            if len(unique_classes) < 2:
                roc_auc_note = "ROC-AUC undefined because only one class is present in y_true."
            else:
                try:
                    # Use positive class index (alert_class if present, else index 1)
                    pos_idx = class_names.index(alert_class) if alert_class in class_names else 1
                    binary_true = (y_true_arr == pos_idx).astype(np.int64)
                    roc_auc = float(roc_auc_score(binary_true, probs_arr[:, pos_idx]))
                    roc_auc_note = f"Binary ROC-AUC computed with positive class '{class_names[pos_idx]}'."
                except ValueError as exc:
                    roc_auc_note = f"ROC-AUC could not be computed: {exc}"
        else:
            if len(unique_classes) < num_classes:
                roc_auc_note = (
                    "Multi-class OvR ROC-AUC requires all classes to appear in y_true."
                )
            else:
                try:
                    roc_auc = float(
                        roc_auc_score(y_true_arr, probs_arr, multi_class="ovr", average="macro")
                    )
                    roc_auc_note = "Multi-class macro One-vs-Rest ROC-AUC."
                except ValueError as exc:
                    roc_auc_note = f"ROC-AUC could not be computed: {exc}"

    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )

    return {
        "num_samples": total_samples,
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "false_alarm_analysis": false_alarm_analysis,
        "roc_auc": roc_auc,
        "roc_auc_note": roc_auc_note,
        "classification_report_text": report_text,
    }
