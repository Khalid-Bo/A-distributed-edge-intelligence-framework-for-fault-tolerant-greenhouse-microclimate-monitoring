"""Train the detector, MIP (node) and TSMP (edge) models and save them in models/.

  python -m scripts.train --csv data/greenhouse.csv        # the paper's Kaggle dataset
  python -m scripts.train --synthetic                       # no download needed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from micgms.data import TRAIN_END, VAL_END, load_csv, split, synthetic
from micgms.detect import RuleDetector
from micgms.mip import MIP
from micgms.tsmp import TSMP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tsmp", default="LSTM", choices=["LSTM", "GRU", "L-TransNet"])
    ap.add_argument("--lookback", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--units", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--ff-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--fast", action="store_true", help="fewer MIP candidates, for quick runs")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    df = load_csv(a.csv) if a.csv else synthetic()
    train, hold = split(df, TRAIN_END)
    val, test = split(hold, VAL_END if a.csv else None, frac=0.5)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    det = RuleDetector().fit(train)
    joblib.dump(det, out / "detector.joblib")

    mip = MIP().fit(train, only=["LR", "kNN", "RF", "LightGBM"] if a.fast else None)
    mip.save(out / "mip.joblib")
    print("MIP selected models:", mip.selected())

    hp = {"units": a.units, "layers": a.layers, "heads": a.heads, "ff_dim": a.ff_dim, "dropout": a.dropout}
    tsmp = TSMP(a.tsmp, a.lookback, hp=hp).fit(train, val, epochs=a.epochs)
    tsmp.save(out / f"tsmp_{a.tsmp}_L{a.lookback}.pt")
    print(f"TSMP {a.tsmp} (look-back {a.lookback}): {tsmp.n_params()} parameters")

    (out / "split.json").write_text(json.dumps({"train_end": str(train.index[-1]), "val_end": str(val.index[-1]),
                                                "test_end": str(test.index[-1])}, indent=2))


if __name__ == "__main__":
    main()
