"""Render reproducible figures from the experiment outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocess import LABELS

ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "result_plot"
CSV = ROOT / "result_csv"


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def flowchart():
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.set(xlim=(0, 10), ylim=(0, 12))
    ax.axis("off")
    steps = [
        "UCI minute readings", "Clean and aggregate by hour",
        "Create time features and chronological splits",
        "Fit class thresholds on training data",
        "Train trees and select parameters on validation",
        "Refit on training + validation", "Evaluate on held-out test data",
        "Save models, metrics and figures",
    ]
    positions = np.linspace(11, 1, len(steps))
    for i, (y, label) in enumerate(zip(positions, steps)):
        ax.text(5, y, label, ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.65", facecolor="#e7f1f6",
                          edgecolor="#29627a", linewidth=1.5))
        if i:
            ax.annotate("", xy=(5, y + .34), xytext=(5, positions[i-1] - .34),
                        arrowprops=dict(arrowstyle="->", color="#29627a", lw=1.5))
    ax.set_title("Decision Tree classification workflow", fontsize=15, pad=15)
    save(fig, "workflow.png")


def render(train):
    PLOTS.mkdir(exist_ok=True)
    flowchart()
    fig, ax = plt.subplots(figsize=(8, 4))
    train.groupby(train.index.hour)["Global_active_power"].mean().plot(
        ax=ax, marker="o", color="#29627a")
    ax.set(xlabel="Hour of day", ylabel="Mean active power (kW)",
           title="Hourly profile in the training period")
    ax.grid(alpha=.25)
    save(fig, "training_hourly_profile.png")
    matrix = pd.read_csv(CSV / "confusion_tuned.csv", index_col=0).loc[LABELS, LABELS]
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix.to_numpy(), cmap="Blues")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted", ylabel="Actual", title="Tuned tree · test period")
    for i in range(3):
        for j in range(3):
            value = int(matrix.iloc[i, j])
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > matrix.to_numpy().max() / 2 else "black")
    fig.colorbar(image, ax=ax, label="Hours")
    save(fig, "confusion_tuned.png")
    importance = pd.read_csv(CSV / "feature_importance.csv").sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance["feature"], importance["importance"], color="#29627a")
    ax.set(xlabel="Impurity-based importance", title="Tuned tree feature importance")
    save(fig, "feature_importance.png")
