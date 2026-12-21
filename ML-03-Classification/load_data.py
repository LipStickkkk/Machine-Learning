"""Download and read the UCI household electricity archive."""
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj
from zipfile import ZipFile
from io import BytesIO

import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "household_power.zip"
BUNDLED = ROOT / "data" / "hourly_uci.csv.gz"
SOURCE = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
MEASUREMENTS = [
    "Global_active_power", "Global_reactive_power", "Voltage",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]


def download():
    """Cache the official archive locally. Never commit the raw measurements."""
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        temporary = ARCHIVE.with_suffix(".part")
        try:
            print("Downloading the UCI archive. This may take a few minutes.", flush=True)
            with urlopen(SOURCE, timeout=120) as response, temporary.open("wb") as output:
                copyfileobj(response, output)
            with ZipFile(temporary) as archive:
                archive.namelist()
            temporary.replace(ARCHIVE)
        finally:
            temporary.unlink(missing_ok=True)
    return ARCHIVE


def read_hourly_raw():
    """Aggregate complete minute readings in chunks into hourly means."""
    parts = []
    with ZipFile(download()) as outer:
        names = outer.namelist()
        nested = next((n for n in names if n.lower().endswith(".zip")), None)
        inner = ZipFile(BytesIO(outer.read(nested))) if nested else outer
        try:
            name = next(n for n in inner.namelist()
                        if n.lower().endswith("household_power_consumption.txt"))
            with inner.open(name) as stream:
                chunks = pd.read_csv(
                    stream, sep=";", na_values="?", usecols=["Date", "Time", *MEASUREMENTS],
                    dtype={c: "float32" for c in MEASUREMENTS}, chunksize=150_000,
                )
                for chunk in chunks:
                    chunk = chunk.dropna(subset=["Date", "Time", *MEASUREMENTS])
                    stamp = pd.to_datetime(chunk["Date"] + " " + chunk["Time"],
                                           format="%d/%m/%Y %H:%M:%S", errors="coerce")
                    chunk = chunk.loc[stamp.notna() & (chunk["Global_active_power"] >= 0)].copy()
                    chunk["hour"] = stamp.loc[chunk.index].dt.floor("h")
                    grouped = chunk.groupby("hour")[MEASUREMENTS].sum()
                    grouped["minutes"] = chunk.groupby("hour").size()
                    parts.append(grouped)
        finally:
            if inner is not outer:
                inner.close()
    sums = pd.concat(parts).groupby(level=0).sum().sort_index()
    sums = sums.loc[sums["minutes"] >= 45].copy()
    sums[MEASUREMENTS] = sums[MEASUREMENTS].div(sums["minutes"], axis=0)
    return sums


def read_hourly(refresh=False):
    """Use the bundled hourly data unless raw UCI data is requested."""
    if refresh:
        return read_hourly_raw()
    if not BUNDLED.exists():
        raise FileNotFoundError(
            "Missing data/hourly_uci.csv.gz. Download the complete project or run "
            "python run_proj.py --refresh-data to read the UCI archive."
        )
    frame = pd.read_csv(BUNDLED, index_col="hour", parse_dates=["hour"]).sort_index()
    if (not set(MEASUREMENTS + ["minutes"]).issubset(frame.columns)
            or not isinstance(frame.index, pd.DatetimeIndex)
            or frame.index.has_duplicates or frame.empty):
        raise ValueError("The bundled hourly dataset has an invalid format.")
    return frame


if __name__ == "__main__":
    print("Hourly records:", len(read_hourly()))
