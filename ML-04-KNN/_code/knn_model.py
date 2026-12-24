"""Time-ordered training, K selection and held-out KNN evaluation."""

from __future__ import annotations

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from power_data import INPUT_COLUMNS, POWER_COLUMN


CLASS_NAMES = ["Low", "Lower-middle", "Upper-middle", "High"]
K_TRIALS = [3, 7, 13, 19, 29]


def class_from_power(power: pd.Series, limits: list[float]) -> pd.Series:
    return pd.cut(power, [-float("inf"), *limits, float("inf")],
                  labels=CLASS_NAMES, right=False).astype("string")


def make_knn(k: int) -> Pipeline:
    return Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("standardize", StandardScaler()),
        ("neighbors", KNeighborsClassifier(n_neighbors=k, weights="uniform",
                                            algorithm="auto", metric="euclidean",
                                            n_jobs=1)),
    ])


def run_classification(hourly: pd.DataFrame) -> dict[str, object]:
    """Use first 60% / next 20% / last 20%, in chronological order."""
    n = len(hourly)
    train_end, valid_end = int(n * .60), int(n * .80)
    train, valid, test = hourly.iloc[:train_end], hourly.iloc[train_end:valid_end], hourly.iloc[valid_end:]

    # Determine class boundaries without using later validation or test readings.
    cutoffs = train[POWER_COLUMN].quantile([.25, .50, .75]).tolist()
    y_train = class_from_power(train[POWER_COLUMN], cutoffs)
    y_valid = class_from_power(valid[POWER_COLUMN], cutoffs)
    y_test = class_from_power(test[POWER_COLUMN], cutoffs)

    candidate_scores: list[dict[str, float | int]] = []
    selected_k, selected_f1 = K_TRIALS[0], -1.0
    for k in K_TRIALS:
        candidate = make_knn(k)
        candidate.fit(train[list(INPUT_COLUMNS)], y_train)
        valid_guess = candidate.predict(valid[list(INPUT_COLUMNS)])
        macro = f1_score(y_valid, valid_guess, labels=CLASS_NAMES,
                         average="macro", zero_division=0)
        candidate_scores.append({"k_neighbors": k,
                                 "validation_accuracy": accuracy_score(y_valid, valid_guess),
                                 "validation_macro_f1": macro})
        if macro > selected_f1:
            selected_k, selected_f1 = k, macro

    model = make_knn(selected_k)
    model.fit(train[list(INPUT_COLUMNS)], y_train)
    test_guess = model.predict(test[list(INPUT_COLUMNS)])
    matrix = confusion_matrix(y_test, test_guess, labels=CLASS_NAMES)
    report = classification_report(y_test, test_guess, labels=CLASS_NAMES,
                                   output_dict=True, zero_division=0)

    return {
        "model": model,
        "scores_by_k": pd.DataFrame(candidate_scores),
        "predictions": pd.DataFrame({"actual": y_test, "predicted": test_guess},
                                     index=test.index),
        "report": pd.DataFrame(report).T,
        "confusion": pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES),
        "summary": {
            "selected_k": selected_k,
            "hours_train": len(train), "hours_validation": len(valid), "hours_test": len(test),
            "cut_low_1_kw": cutoffs[0], "cut_low_2_kw": cutoffs[1],
            "cut_high_kw": cutoffs[2],
            "accuracy": accuracy_score(y_test, test_guess),
            "macro_precision": precision_score(y_test, test_guess, labels=CLASS_NAMES,
                                                average="macro", zero_division=0),
            "macro_recall": recall_score(y_test, test_guess, labels=CLASS_NAMES,
                                          average="macro", zero_division=0),
            "macro_f1": f1_score(y_test, test_guess, labels=CLASS_NAMES,
                                 average="macro", zero_division=0),
        },
    }
