"""Create time-ordered splits and labels from training-only quantiles."""
import numpy as np
import pandas as pd

LABELS = ["Low", "Medium", "High"]
FEATURES = [
    "Global_reactive_power", "Voltage", "Sub_metering_1", "Sub_metering_2",
    "Sub_metering_3", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "month_sin", "month_cos", "weekend",
]


def make_features(hourly):
    frame = hourly.copy().sort_index()
    for name, values, period in [
        ("hour", frame.index.hour, 24),
        ("weekday", frame.index.day_of_week, 7),
        ("month", frame.index.month - 1, 12),
    ]:
        angle = 2 * np.pi * values / period
        frame[name + "_sin"] = np.sin(angle)
        frame[name + "_cos"] = np.cos(angle)
    frame["weekend"] = (frame.index.day_of_week >= 5).astype(int)
    return frame


def label_power(values, thresholds):
    low, high = thresholds
    return np.select([values <= low, values <= high], LABELS[:2], default=LABELS[2])


def prepare(hourly):
    frame = make_features(hourly).dropna(subset=FEATURES + ["Global_active_power"])
    if len(frame) < 30:
        raise ValueError("At least 30 complete hourly records are required.")
    train_end, valid_end = int(len(frame) * .6), int(len(frame) * .8)
    thresholds = tuple(float(x) for x in frame["Global_active_power"].iloc[:train_end].quantile([1/3, 2/3]))
    if thresholds[0] >= thresholds[1]:
        raise ValueError("Training quantiles must be distinct.")
    frame["label"] = label_power(frame["Global_active_power"], thresholds)
    return (frame.iloc[:train_end].copy(), frame.iloc[train_end:valid_end].copy(),
            frame.iloc[valid_end:].copy(), thresholds)
