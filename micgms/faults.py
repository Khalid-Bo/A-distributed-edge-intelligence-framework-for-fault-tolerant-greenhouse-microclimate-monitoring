"""Fault injection used in the evaluation: outages, stuck, offset and drift (Section 3.4 of the paper)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def outage(df: pd.DataFrame, cols: list[str], start: int, steps: int) -> pd.DataFrame:
    y = df.copy()
    y.iloc[start:start + steps, [y.columns.get_loc(c) for c in cols]] = np.nan
    return y


def stuck(x: np.ndarray, start: int, steps: int) -> np.ndarray:
    y = x.copy()
    y[start:start + steps] = y[start - 1]
    return y


def offset(x: np.ndarray, start: int, steps: int, frac: float, value_range: float) -> np.ndarray:
    y = x.copy()
    y[start:start + steps] += frac * value_range
    return y


def drift(x: np.ndarray, start: int, steps: int, frac: float, value_range: float) -> np.ndarray:
    y = x.copy()
    y[start:start + steps] += np.linspace(0, frac * value_range, steps)
    return y
