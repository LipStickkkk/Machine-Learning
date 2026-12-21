"""Train a baseline and select a tree using only the validation period."""
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier

from preprocess import FEATURES, LABELS

ROOT = Path(__file__).resolve().parent


def evaluate(model, frame):
    prediction = model.predict(frame[FEATURES])
    report = classification_report(frame["label"], prediction, labels=LABELS,
                                   output_dict=True, zero_division=0)
    metrics = {
        "accuracy": accuracy_score(frame["label"], prediction),
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "f1_macro": report["macro avg"]["f1-score"],
    }
    matrix = confusion_matrix(frame["label"], prediction, labels=LABELS)
    return metrics, matrix, report


def train_models(train, valid, test, thresholds):
    for name in ("model", "result_csv"):
        (ROOT / name).mkdir(exist_ok=True)
    trials = []
    for depth, leaf, criterion in product([4, 8, 12, None], [10, 40, 100], ["gini", "entropy"]):
        params = dict(max_depth=depth, min_samples_leaf=leaf, criterion=criterion, random_state=42)
        model = DecisionTreeClassifier(**params).fit(train[FEATURES], train["label"])
        score = f1_score(valid["label"], model.predict(valid[FEATURES]), average="macro", zero_division=0)
        trials.append((score, params))
    # Prefer shallower trees and larger leaves when validation scores tie.
    best_score, best_params = max(trials, key=lambda item: (
        item[0], -(item[1]["max_depth"] or 10**9), item[1]["min_samples_leaf"]))
    pd.DataFrame([{**p, "validation_f1_macro": s} for s, p in trials]).to_csv(
        ROOT / "result_csv/tuning.csv", index=False)
    development = pd.concat([train, valid])
    models = {
        "baseline": DecisionTreeClassifier(random_state=42),
        "tuned": DecisionTreeClassifier(**best_params),
    }
    rows, reports = [], []
    for name, model in models.items():
        model.fit(development[FEATURES], development["label"])
        metrics, matrix, report = evaluate(model, test)
        rows.append({"model": name, **metrics, "depth": model.get_depth(), "leaves": model.get_n_leaves()})
        pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
            ROOT / f"result_csv/confusion_{name}.csv", index_label="actual")
        for label in LABELS:
            reports.append({"model": name, "class": label, **report[label]})
        joblib.dump({"model": model, "features": FEATURES, "thresholds": thresholds,
                     "labels": LABELS, "sklearn_version": sklearn.__version__},
                    ROOT / f"model/dt_{name}.pkl")
    pd.DataFrame(rows).to_csv(ROOT / "result_csv/metrics.csv", index=False)
    pd.DataFrame(reports).to_csv(ROOT / "result_csv/class_metrics.csv", index=False)
    pd.DataFrame({"feature": FEATURES, "importance": models["tuned"].feature_importances_}).sort_values(
        "importance", ascending=False).to_csv(ROOT / "result_csv/feature_importance.csv", index=False)
    metadata = {
        "thresholds_kw": list(thresholds), "best_params": best_params,
        "best_validation_f1_macro": best_score, "sklearn_version": sklearn.__version__,
        "splits": {name: {"rows": len(f), "start": str(f.index.min()), "end": str(f.index.max())}
                   for name, f in [("train", train), ("validation", valid), ("test", test)]},
    }
    (ROOT / "result_csv/experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return rows
