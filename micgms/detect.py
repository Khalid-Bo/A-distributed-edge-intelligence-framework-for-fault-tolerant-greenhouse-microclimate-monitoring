"""Mist-layer validation with the paper's three rules, plus a stuck-value rule.

(i) availability: no valid value arrived
(ii) hard range: outside the sensor datasheet limits
(iii) plausible range: outside the 0.1st-99.9th percentile of the training data
(iv) stuck: more identical consecutive values than the longest run seen in training
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import pandas as pd

from . import VARIABLES

# DHT22 (temperature, humidity), BH1750 (illuminance), CCS811 (eCO2, TVOC)
HARD_RANGE = {
    "temperature": (-40.0, 80.0),
    "humidity": (0.0, 100.0),
    "illuminance": (0.0, 65535.0),
    "eco2": (400.0, 32768.0),
    "tvoc": (0.0, 32768.0),
}


def _longest_run(x: np.ndarray) -> int:
    best = run = 1
    for a, b in pairwise(x):
        run = run + 1 if np.isfinite(a) and a == b else 1
        best = max(best, run)
    return best


@dataclass
class RuleDetector:
    plausible: dict[str, tuple[float, float]] = field(default_factory=dict)
    max_run: dict[str, int] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> RuleDetector:
        for v in VARIABLES:
            x = train[v].dropna().to_numpy()
            self.plausible[v] = (float(np.percentile(x, 0.1)), float(np.percentile(x, 99.9)))
            # illuminance is legitimately 0 for hours at night, so the stuck rule ignores zeros
            xs = train[v].to_numpy()
            if v == "illuminance":
                xs = np.where(xs == 0, np.nan, xs)
            self.max_run[v] = _longest_run(xs)
        return self

    def check(self, var: str, value: float | None, recent: list[float] | None = None) -> str | None:
        """Return the rule that failed for one reading, or None if it is valid."""
        if value is None or not np.isfinite(value):
            return "availability"
        lo, hi = HARD_RANGE[var]
        if not lo <= value <= hi:
            return "hard_range"
        plo, phi = self.plausible.get(var, (-np.inf, np.inf))
        if not plo <= value <= phi:
            return "plausible_range"
        if recent and not (var == "illuminance" and value == 0):
            run = 1
            for r in reversed(recent):
                if r != value:
                    break
                run += 1
            if run > self.max_run.get(var, 10**9):
                return "stuck"
        return None

    def flags(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(False, index=df.index, columns=list(VARIABLES))
        for v in VARIABLES:
            x = df[v].to_numpy()
            for i, val in enumerate(x):
                out.iat[i, out.columns.get_loc(v)] = self.check(v, val, list(x[max(0, i - 200):i])) is not None
        return out
