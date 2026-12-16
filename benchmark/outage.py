"""How long an outage can each mechanism bridge better than a simple estimate?

Single-sensor outage  -> MIP vs last observed value vs linear interpolation (offline reference).
Whole-node outage     -> TSMP (recursive) vs persistence vs seasonal naive.
Run after scripts.train. Writes benchmark/results_local.md (the paper results are in results.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from micgms import UNITS, VARIABLES
from micgms.data import load_csv, synthetic
from micgms.mip import MIP
from micgms.tsmp import TSMP, persistence, seasonal_naive

DURATIONS = {"10 min": 1, "1 h": 6, "2 h": 12, "6 h": 36, "12 h": 72, "24 h": 144}


def run(df: pd.DataFrame, models: Path, tsmp_file: str, trials: int, seed: int) -> str:
    split = json.loads((models / "split.json").read_text())
    test = df.loc[pd.Timestamp(split["val_end"]) + pd.Timedelta("10min"):]
    hist_all = df.loc[: split["test_end"]]
    mip = MIP.load(models / "mip.joblib")
    tsmp = TSMP.load(models / tsmp_file)
    rng = np.random.default_rng(seed)
    arr = test[list(VARIABLES)].to_numpy()
    lines = [f"Test period: {test.index[0]} to {test.index[-1]}, {trials} random outages per duration.", ""]

    lines += ["### Single-sensor outage (MAE)", "",
              "| Variable | Outage | MIP | Last value | Interpolation (offline) |", "|---|---|---|---|---|"]
    for v in VARIABLES:
        j = VARIABLES.index(v)
        mip_pred = mip.predict(test.ffill(), v)
        for label, n in DURATIONS.items():
            e_mip, e_lv, e_int = [], [], []
            for _ in range(trials):
                s = int(rng.integers(1, len(arr) - n - 1))
                truth = arr[s:s + n, j]
                if not np.all(np.isfinite(truth)) or not np.isfinite(arr[s - 1, j]) or not np.isfinite(arr[s + n, j]):
                    continue
                e_mip.append(np.mean(np.abs(mip_pred[s:s + n] - truth)))
                e_lv.append(np.mean(np.abs(arr[s - 1, j] - truth)))
                interp = np.interp(np.arange(1, n + 1), [0, n + 1], [arr[s - 1, j], arr[s + n, j]])
                e_int.append(np.mean(np.abs(interp - truth)))
            if e_mip:
                lines.append(f"| {v} ({UNITS[v]}) | {label} | {np.mean(e_mip):.3g} | {np.mean(e_lv):.3g} | {np.mean(e_int):.3g} |")

    lines += ["", f"### Whole-node outage, all five variables ({tsmp.name}, look-back {tsmp.lookback}): NRMSE averaged over variables", "",
              "| Outage | TSMP | Persistence | Seasonal naive |", "|---|---|---|---|"]
    full = hist_all[list(VARIABLES)].to_numpy()
    offset = len(hist_all) - len(test)
    rngs = np.nanmax(arr, axis=0) - np.nanmin(arr, axis=0)
    for label, n in DURATIONS.items():
        errs = {"tsmp": [], "pers": [], "seas": []}
        for _ in range(trials):
            s = int(rng.integers(max(tsmp.lookback, 144), len(arr) - n)) + offset
            hist, truth = full[:s], full[s:s + n]
            if not (np.all(np.isfinite(truth)) and np.all(np.isfinite(hist[-144:]))):
                continue
            for k, pred in (("tsmp", tsmp.forecast(hist, n)), ("pers", persistence(hist, n)), ("seas", seasonal_naive(hist, n))):
                errs[k].append(np.mean(np.sqrt(np.mean((pred - truth) ** 2, axis=0)) / rngs))
        if errs["tsmp"]:
            lines.append(f"| {label} | {np.mean(errs['tsmp']):.4f} | {np.mean(errs['pers']):.4f} | {np.mean(errs['seas']):.4f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--models", default="models")
    ap.add_argument("--tsmp-file", default="tsmp_LSTM_L6.pt")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = load_csv(a.csv) if a.csv else synthetic()
    table = run(df, Path(a.models), a.tsmp_file, a.trials, a.seed)
    print(table)
    Path(__file__).with_name("results_local.md").write_text(table + "\n", encoding="utf-8")
