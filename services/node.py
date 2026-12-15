"""Mist layer: one Multisensory Monitoring Node (MMN).

Request-driven, as in the paper: the node waits for a request from the edge coordinator,
reads its sensors (here: replayed from the dataset, with injected faults), validates each
reading with the three rules, rebuilds ONE failed sensor with MIP, and answers in JSON.
If more than one sensor fails it sends an error; if the node is "down" it does not answer.
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd

from micgms import VARIABLES
from micgms.data import load_csv, synthetic
from micgms.mip import MIP

from .common import MODELS, connect

NODE_ID = os.getenv("NODE_ID", "node1")
CSV = os.getenv("CSV")
SCENARIO = os.getenv("FAULT_SCENARIO", "cycle")  # cycle | none
SOURCE = os.getenv("SOURCE", "replay")  # replay (dataset) | i2c (real ESP32 via firmware/master/mmn_reader.py)

# fault cycle (in requests): normal, one sensor lost, normal, two sensors lost, normal, node down
CYCLE = [("ok", 40), ("single", 20), ("ok", 30), ("multi", 15), ("ok", 30), ("down", 15)]


def fault_at(i: int) -> str:
    if SCENARIO == "none":
        return "ok"
    i %= sum(n for _, n in CYCLE)
    for state, n in CYCLE:
        if i < n:
            return state
        i -= n
    return "ok"


def main() -> None:
    df = (load_csv(CSV) if CSV else synthetic()).ffill()
    det = joblib.load(MODELS / "detector.joblib")
    mip = MIP.load(MODELS / "mip.joblib")
    history: dict[str, list[float]] = {v: [] for v in VARIABLES}
    state = {"i": 0}
    client = connect(f"mmn-{NODE_ID}")

    def sense(i: int):
        """One reading: from the real node over I2C, or replayed from the dataset with injected faults."""
        if SOURCE == "i2c":
            from firmware.master.mmn_reader import read_frame
            out = read_frame(last_seq=state.get("seq"))
            if out is None:
                return None, None, {}
            state["seq"] = out[2]
            return out[0], pd.Timestamp.now(), {}
        row, ts = df.iloc[i % len(df)], df.index[i % len(df)]
        fault = fault_at(i)
        if fault == "down":
            return None, ts, {}
        reading = {v: float(row[v]) for v in VARIABLES}
        if fault == "single":
            reading["temperature"] = None
        elif fault == "multi":
            reading["eco2"] = reading["tvoc"] = None
        return reading, ts, {v: float(row[v]) for v in VARIABLES}

    def on_request(c, userdata, msg):
        i = state["i"]
        state["i"] += 1
        reading, ts, truth = sense(i)
        if reading is None:
            return  # no answer: the coordinator must detect the lost node
        failed = [v for v in VARIABLES if det.check(v, reading[v], history[v][-200:]) is not None]
        msg_out = {"node": NODE_ID, "ts": ts.isoformat(), "truth": truth}
        if len(failed) > 1:
            msg_out |= {"error": "multi_fault", "failed": failed,
                        "values": {v: reading[v] for v in VARIABLES if v not in failed}}
        else:
            if failed:
                v = failed[0]
                known = {k: x for k, x in reading.items() if k != v}
                reading[v] = mip.predict_one(known | {v: np.nan}, v, ts)
            msg_out |= {"values": reading, "reconstructed": failed, "method": "MIP" if failed else None}
        for v in VARIABLES:
            if reading.get(v) is not None and v not in failed:
                history[v].append(reading[v])
        c.publish(f"micgms/data/{NODE_ID}", json.dumps(msg_out), qos=1)

    client.on_message = on_request
    client.subscribe(f"micgms/request/{NODE_ID}", qos=1)
    print(f"{NODE_ID} ready", flush=True)
    client.loop_forever()


if __name__ == "__main__":
    main()
