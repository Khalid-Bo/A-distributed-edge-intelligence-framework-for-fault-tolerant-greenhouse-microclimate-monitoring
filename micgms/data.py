"""Load the greenhouse dataset used in the paper, or synthetic data with the same variables.

Paper data: M. Boonman, "Greenhouse Sensor Data - 10 minute interval", Kaggle, 2021
(https://www.kaggle.com/datasets/marcelboonman/greenhouse-sensor-data-10-minute-interval). Download the
CSV yourself (Kaggle account needed) and put it in data/. Indoor columns (greenhouse_temperature,
greenhouse_relative__humidity, greenhouse_illuminance, greenhouse_eco2, greenhouse_tvoc) are matched
by keyword; outdoor columns are ignored. Decimal commas are handled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import VARIABLES

KEYWORDS = {
    "temperature": ("temp",),
    "humidity": ("humid", "rh"),
    "illuminance": ("lux", "light", "illum"),
    "eco2": ("co2",),
    "tvoc": ("tvoc", "voc"),
}
OUTDOOR = ("out", "ext")
TRAIN_END = "2021-06-09 10:20"  # paper split: train 80 %, then validation and test 10 % each
VAL_END = "2021-06-21 15:10"


def _match(columns: list[str], var: str) -> str | None:
    for c in columns:
        lc = c.lower()
        if any(k in lc for k in KEYWORDS[var]) and not any(o in lc for o in OUTDOOR):
            return c
    return None


def load_csv(path: str, columns: dict[str, str] | None = None, time_col: str | None = None) -> pd.DataFrame:
    raw = pd.read_csv(path)
    for c in raw.columns:  # some exports use decimal commas
        if not pd.api.types.is_numeric_dtype(raw[c]) and not any(k in c.lower() for k in ("time", "date")):
            raw[c] = pd.to_numeric(raw[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    cols = list(raw.columns)
    tcol = time_col or next(c for c in cols if any(k in c.lower() for k in ("time", "date")))
    mapping = dict(columns or {})
    for v in VARIABLES:
        mapping.setdefault(v, _match(cols, v))
    missing = [v for v, c in mapping.items() if c is None]
    if missing:
        raise ValueError(f"Could not find columns for {missing}. Columns are {cols}. Pass columns={{var: name}}.")
    df = raw[[tcol] + [mapping[v] for v in VARIABLES]].copy()
    df.columns = ["time", *VARIABLES]
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index()
    df.index = df.index.round("10min")
    df = df[~df.index.duplicated()].asfreq("10min")  # missing slots (e.g. the DST hour) become NaN, as in the paper
    return df.astype(float)


def synthetic(days: int = 40, seed: int = 0) -> pd.DataFrame:
    """Greenhouse-like data with the five variables at 10 min, for tests and the demo."""
    rng = np.random.default_rng(seed)
    n = days * 144
    idx = pd.date_range("2024-01-01", periods=n, freq="10min")
    h = idx.hour + idx.minute / 60
    sun = np.clip(np.sin(np.pi * (h - 6) / 14), 0, None)
    weather = np.convolve(rng.normal(0, 1, n), np.ones(144) / 12, mode="same")
    lux = 30000 * sun * (1 + 0.15 * weather) + rng.normal(0, 600, n)
    temp = 18 + 14 * sun + 1.5 * weather + rng.normal(0, 0.4, n)
    hum = 85 - 1.6 * (temp - 18) + rng.normal(0, 1.5, n)
    eco2 = 420 + 40 * (temp - 18) + rng.normal(0, 20, n)
    tvoc = 0.15 * (eco2 - 400) + rng.normal(0, 4, n)
    df = pd.DataFrame({"temperature": temp, "humidity": np.clip(hum, 0, 100), "illuminance": np.clip(lux, 0, None),
                       "eco2": np.clip(eco2, 400, None), "tvoc": np.clip(tvoc, 0, None)}, index=idx)
    return df


def time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour and Night, as in the paper (Night = 18:00 to 06:00)."""
    hour = index.hour
    return pd.DataFrame({"hour": hour.astype(float), "night": ((hour >= 18) | (hour < 6)).astype(float)}, index=index)


def split(df: pd.DataFrame, train_end: str | None = None, frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split. Uses the paper's date if it falls inside the data, else `frac`."""
    if train_end and df.index[0] < pd.Timestamp(train_end) < df.index[-1]:
        cut = pd.Timestamp(train_end)
        return df.loc[:cut], df.loc[cut + pd.Timedelta("10min"):]
    k = int(len(df) * frac)
    return df.iloc[:k], df.iloc[k:]
