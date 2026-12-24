"""Household power data loading and hour-level feature construction."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


INPUT_COLUMNS = (
    "Global_reactive_power",
    "Voltage",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
)
POWER_COLUMN = "Global_active_power"


def read_minute_file(path: Path) -> pd.DataFrame:
    """Read the UCI semicolon-delimited file and return sorted numeric readings."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            member = next((name for name in zf.namelist()
                           if name.lower().endswith("household_power_consumption.txt")), None)
            if member is None:
                raise ValueError("ไม่พบ household_power_consumption.txt ในไฟล์ ZIP")
            with zf.open(member) as stream:
                frame = pd.read_csv(stream, sep=";", na_values=["?", ""],
                                    low_memory=False)
    else:
        frame = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False)

    timestamps = pd.to_datetime(
        frame["Date"].astype("string") + " " + frame["Time"].astype("string"),
        format="%d/%m/%Y %H:%M:%S", errors="coerce")
    numbers = frame.drop(columns=["Date", "Time"]).apply(pd.to_numeric, errors="coerce")
    numbers.index = timestamps
    numbers = numbers.loc[numbers.index.notna()].sort_index()
    return numbers.loc[~numbers.index.duplicated(keep="first")]


def build_hour_table(minute_values: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hours and build cyclic calendar variables."""
    hour_table = minute_values.resample("1h").agg("mean")
    observed = minute_values[POWER_COLUMN].resample("1h").count()
    hour_table = hour_table.loc[observed.ge(45)].copy()
    hour_table["n_valid_power_minutes"] = observed.loc[hour_table.index]

    clock = hour_table.index.hour.to_numpy()
    weekday = hour_table.index.day_of_week.to_numpy()
    hour_table["hour_sin"] = np.sin(clock * (2 * np.pi / 24))
    hour_table["hour_cos"] = np.cos(clock * (2 * np.pi / 24))
    hour_table["weekday_sin"] = np.sin(weekday * (2 * np.pi / 7))
    hour_table["weekday_cos"] = np.cos(weekday * (2 * np.pi / 7))
    hour_table.index.name = "timestamp"
    return hour_table


def load_hour_table(path: Path) -> pd.DataFrame:
    return build_hour_table(read_minute_file(path))
