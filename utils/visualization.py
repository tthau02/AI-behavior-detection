"""Headless Matplotlib visualization utilities for evaluation and training charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def save_confusion_matrix_plot(
    cm: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Render and save a clean confusion matrix heatmap as PNG."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig_size = max(5.5, 1.4 * len(class_names) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    thresh = cm_arr.max() / 2.0 if cm_arr.size > 0 else 0.0
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            count = int(cm_arr[i, j])
            pct = (count / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            color = "white" if count > thresh else "black"
            ax.text(j, i, f"{count}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=10)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_training_charts(
    history: Sequence[dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Generate training loss, validation loss, and accuracy/F1 PNG charts from history."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    if not history:
        return saved

    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row.get("train_loss", 0.0)) for row in history]
    val_loss = [float(row.get("val_loss", 0.0)) for row in history]
    train_acc = [float(row.get("train_accuracy", 0.0)) for row in history]
    val_acc = [float(row.get("val_accuracy", 0.0)) for row in history]
    val_f1 = [float(row.get("val_macro_f1", 0.0)) for row in history]

    # 1. Training loss chart
    train_loss_path = out_dir / "training_loss.png"
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, train_loss, marker="o", linewidth=2, color="#1f77b4", label="Train Loss")
    ax.set_title("Training Loss per Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(train_loss_path, dpi=150)
    plt.close(fig)
    saved["training_loss_chart"] = train_loss_path

    # 2. Validation loss chart (with train loss comparison)
    val_loss_path = out_dir / "validation_loss.png"
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, train_loss, marker="o", linewidth=1.8, linestyle="--", color="#1f77b4", label="Train Loss")
    ax.plot(epochs, val_loss, marker="s", linewidth=2.0, color="#d62728", label="Validation Loss")
    ax.set_title("Training vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(val_loss_path, dpi=150)
    plt.close(fig)
    saved["validation_loss_chart"] = val_loss_path

    # 3. Accuracy & Macro F1 chart
    acc_path = out_dir / "accuracy_chart.png"
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, train_acc, marker="o", linewidth=1.8, color="#2ca02c", label="Train Accuracy")
    ax.plot(epochs, val_acc, marker="s", linewidth=2.0, color="#ff7f0e", label="Validation Accuracy")
    ax.plot(epochs, val_f1, marker="^", linewidth=2.0, linestyle="-.", color="#9467bd", label="Validation Macro F1")
    ax.set_title("Accuracy and Validation Macro F1 per Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)
    saved["accuracy_chart"] = acc_path

    return saved


def save_reliability_diagram(
    before_bins: Sequence[dict[str, Any]],
    after_bins: Sequence[dict[str, Any]],
    before_ece: float,
    after_ece: float,
    temperature: float,
    output_path: str | Path,
) -> Path:
    """Save side-by-side Reliability Diagram comparing calibration before vs after Temperature Scaling."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    panels = [
        (axes[0], before_bins, f"Before Calibration (T=1.00, ECE={before_ece:.4f})", "#d62728"),
        (axes[1], after_bins, f"After Temperature Scaling (T={temperature:.2f}, ECE={after_ece:.4f})", "#1f77b4"),
    ]
    for ax, bins, title, color in panels:
        centers = [0.5 * (b["bin_lower"] + b["bin_upper"]) for b in bins]
        widths = [max(0.02, (b["bin_upper"] - b["bin_lower"]) * 0.85) for b in bins]
        accs = [b["accuracy"] if b["count"] > 0 else 0.0 for b in bins]
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", linewidth=1.5, label="Perfect Calibration")
        ax.bar(centers, accs, width=widths, alpha=0.72, color=color, edgecolor="black", label="Observed Accuracy")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Predicted Confidence")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.5)

    axes[0].set_ylabel("Empirical Accuracy")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_threshold_curve_plot(
    sweep_rows: Sequence[dict[str, Any]],
    recommended_threshold: float,
    max_fpr: float,
    alert_class: str,
    output_path: str | Path,
) -> Path:
    """Plot Precision, Recall, F1, and False Positive Rate across confidence thresholds."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not sweep_rows:
        return out

    thresholds = [float(r["threshold"]) for r in sweep_rows]
    precision = [float(r["precision"]) for r in sweep_rows]
    recall = [float(r["recall"]) for r in sweep_rows]
    f1 = [float(r["f1_score"]) for r in sweep_rows]
    fpr = [float(r["fpr"]) for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(thresholds, precision, linewidth=1.8, color="#1f77b4", label="Precision")
    ax.plot(thresholds, recall, linewidth=1.8, color="#2ca02c", label="Recall")
    ax.plot(thresholds, f1, linewidth=2.2, color="#9467bd", label="F1-score")
    ax.plot(thresholds, fpr, linewidth=2.0, linestyle="--", color="#d62728", label=f"FPR ({alert_class} false alarm)")
    ax.axhline(max_fpr, color="#d62728", linestyle=":", linewidth=1.2, label=f"Max FPR Target ({max_fpr:.2f})")
    ax.axvline(
        recommended_threshold,
        color="#ff7f0e",
        linestyle="-.",
        linewidth=1.8,
        label=f"Recommended Threshold ({recommended_threshold:.2f})",
    )
    ax.set_xlim(min(thresholds), max(thresholds))
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Metric Value")
    ax.set_title(f"Threshold Optimization on Validation Set ({alert_class})")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
