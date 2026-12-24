"""Run the KNN household electricity classification from end to end."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from knn_model import run_classification
from power_data import load_hour_table
from visualize import save_figures


PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="พาธไฟล์ household_power_consumption.txt หรือ .zip")
    args = parser.parse_args()

    hourly = load_hour_table(args.data)
    result = run_classification(hourly)
    out = PROJECT / "_evaluation"
    prediction_dir = PROJECT / "_result"
    compatibility_results = PROJECT / "results"
    out.mkdir(exist_ok=True)
    prediction_dir.mkdir(exist_ok=True)
    compatibility_results.mkdir(exist_ok=True)
    result["scores_by_k"].to_csv(out / "validation_k_scores.csv", index=False)
    result["predictions"].to_csv(prediction_dir / "test_predictions.csv")
    result["report"].to_csv(out / "per_class_metrics.csv")
    result["confusion"].rename_axis("actual").to_csv(out / "confusion_matrix.csv")
    pd.DataFrame([result["summary"]]).to_csv(out / "summary.csv", index=False)
    result["scores_by_k"].to_csv(compatibility_results / "validation_k_scores.csv", index=False)
    result["predictions"].to_csv(compatibility_results / "test_predictions.csv")
    result["report"].to_csv(compatibility_results / "per_class_metrics.csv")
    result["confusion"].rename_axis("actual").to_csv(
        compatibility_results / "confusion_matrix.csv")
    pd.DataFrame([result["summary"]]).to_csv(compatibility_results / "summary.csv", index=False)
    save_figures(hourly, result["scores_by_k"], result["confusion"],
                 PROJECT / "_plot_result")
    save_figures(hourly, result["scores_by_k"], result["confusion"], PROJECT / "figures")

    print("KNN household electricity classification results")
    print(pd.Series(result["summary"]).to_string())
    print(f"Evaluation files: {out}")
    print(f"Prediction files: {prediction_dir}")


if __name__ == "__main__":
    main()
