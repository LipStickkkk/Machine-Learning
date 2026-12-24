"""Save a workflow diagram and experiment plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def save_figures(hourly: pd.DataFrame, scores: pd.DataFrame,
                 confusion: pd.DataFrame, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    daily = hourly["Global_active_power"].resample("D").mean()
    axes[0].plot(daily.index, daily, color="#2b6d9a", linewidth=.65)
    axes[0].set(title="Daily mean household electricity use", ylabel="Active power (kW)")
    axes[0].grid(alpha=.2)
    axes[1].plot(scores["k_neighbors"], scores["validation_macro_f1"],
                 marker="o", color="#c65e2f")
    axes[1].set(title="Select K using validation data", xlabel="Number of neighbors (K)",
                ylabel="Validation macro-F1", xticks=scores["k_neighbors"], ylim=(0, 1))
    axes[1].grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(destination / "power_and_k_selection.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ConfusionMatrixDisplay(confusion.to_numpy(), display_labels=confusion.index).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Test confusion matrix")
    fig.tight_layout()
    fig.savefig(destination / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)

    stages = ["Read minute\nmeasurements", "Parse time and\nmark missing values",
              "Aggregate to\nhourly means", "Split by time\n60 / 20 / 20",
              "Create 4 classes\nfrom training data", "Impute and\nscale features",
              "Select K on\nvalidation data", "Test and\nreport results"]
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.set_axis_off()
    positions = np.linspace(.065, .935, len(stages))
    for i, (x, label) in enumerate(zip(positions, stages)):
        ax.text(x, .52, label, ha="center", va="center", fontsize=9,
                transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=.55", "facecolor": "#edf4f8",
                      "edgecolor": "#39799d"})
        if i + 1 < len(stages):
            ax.annotate("", xy=(positions[i + 1] - .046, .52), xytext=(x + .046, .52),
                        xycoords=ax.transAxes,
                        arrowprops={"arrowstyle": "->", "color": "#555", "lw": 1.2})
    fig.savefig(destination / "workflow.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
