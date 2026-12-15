import numpy as np

from micgms import VARIABLES
from micgms.data import split, synthetic
from micgms.detect import RuleDetector
from micgms.mip import MIP
from micgms.tsmp import TSMP, persistence


def data():
    df = synthetic(days=12)
    return split(df)


def test_rules():
    train, _ = data()
    det = RuleDetector().fit(train)
    assert det.check("humidity", None) == "availability"
    assert det.check("humidity", 120.0) == "hard_range"
    assert det.check("temperature", 75.0) == "plausible_range"
    assert det.check("eco2", 600.0, [600.0] * 500) == "stuck"
    assert det.check("illuminance", 0.0, [0.0] * 500) is None  # dark nights are valid
    assert det.check("temperature", float(train["temperature"].median())) is None


def test_mip_rebuilds_one_sensor_better_than_mean():
    train, test = data()
    mip = MIP().fit(train, only=["LR", "kNN"], folds=3)
    pred = mip.predict(test, "temperature")
    err = np.mean(np.abs(pred - test["temperature"]))
    naive = np.mean(np.abs(train["temperature"].mean() - test["temperature"]))
    assert err < 0.5 * naive


def test_tsmp_forecast_shape_and_scale():
    train, test = data()
    m = TSMP("GRU", lookback=6).fit(train, epochs=2)
    hist = test[list(VARIABLES)].to_numpy()[:50]
    out = m.forecast(hist, steps=12)
    assert out.shape == (12, 5)
    assert np.all(np.abs(out - persistence(hist, 12)) < 5 * hist.std(axis=0) + 1)


def test_loader_reads_paper_columns(tmp_path):
    import pandas as pd

    from micgms.data import load_csv
    p = tmp_path / "gh.csv"
    pd.DataFrame({
        "timestamp": ["2021-03-03 20:10:00", "2021-03-03 20:20:00", "2021-03-03 20:40:00"],
        "greenhouse_temperature": ["13,2", "13,1", "13,0"],
        "greenhouse_relative__humidity": ["68,0", "68,2", "68,4"],
        "greenhouse_illuminance": ["0", "0", "0"],
        "greenhouse_tvoc": ["370", "372", "371"],
        "greenhouse_eco2": ["1080", "1090", "1085"],
        "outside_temperature": ["9,0", "8,9", "8,8"],
    }).to_csv(p, index=False)
    df = load_csv(str(p))
    assert list(df.columns) == list(VARIABLES)
    assert len(df) == 4 and df.iloc[2].isna().all()  # missing 20:30 slot becomes NaN
    assert df.iloc[0]["temperature"] == 13.2


def test_mmn_frame_decoding():
    import struct

    from firmware.master.mmn_reader import FMT, crc16, decode
    body = struct.pack("<5fBB", 24.5, 60.0, float("nan"), 800.0, 120.0, 0b0000_0010, 7)
    frame = body + struct.pack("<H", crc16(body))
    assert len(frame) == struct.calcsize(FMT) == 24
    values, status, seq = decode(frame)
    assert values["temperature"] == 24.5 and values["illuminance"] is None and seq == 7 and status == 2
    assert decode(frame[:-1] + bytes([frame[-1] ^ 1])) is None  # bad CRC rejected
    stale = struct.pack("<5fBB", 1, 1, 1, 1, 1, 128, 8)
    assert decode(stale + struct.pack("<H", crc16(stale))) is None  # not-ready frame rejected
