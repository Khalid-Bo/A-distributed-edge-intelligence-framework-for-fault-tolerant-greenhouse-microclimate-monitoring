"""Edge layer: the Edge Coordinator Server (ECS).

Requests data from each node in turn, keeps each node's history, and uses TSMP to forecast
the missing values when a node reports several failed sensors or does not answer in time.
Every value is stored in InfluxDB with its source: measured, MIP (node) or TSMP (edge).
After 5 consecutive failures of a node it raises a hardware/communication warning.
"""
from __future__ import annotations

import json
import os
import queue
import time
import urllib.request

import numpy as np

from micgms import VARIABLES
from micgms.tsmp import TSMP

from .common import MODELS, connect

NODES = os.getenv("NODES", "node1").split(",")
PERIOD_S = float(os.getenv("PERIOD_S", "1.0"))  # one request per node per period (stands for 10 min)
TIMEOUT_S = float(os.getenv("TIMEOUT_S", "0.5"))
INFLUX = os.getenv("INFLUX_URL", "http://localhost:8086")
DB = os.getenv("INFLUX_DB", "micgms")
TSMP_FILE = os.getenv("TSMP_FILE", "tsmp_LSTM_L6.pt")


def influx(lines: list[str]) -> None:
    try:
        urllib.request.urlopen(urllib.request.Request(f"{INFLUX}/write?db={DB}&precision=s",
                                                      data="\n".join(lines).encode(), method="POST"), timeout=5)
    except OSError as e:
        print("influx write failed:", e, flush=True)


def main() -> None:
    while True:
        try:
            urllib.request.urlopen(urllib.request.Request(f"{INFLUX}/query?q=CREATE%20DATABASE%20{DB}", method="POST"), timeout=5)
            break
        except OSError:
            print("waiting for InfluxDB...", flush=True)
            time.sleep(2)
    tsmp = TSMP.load(MODELS / TSMP_FILE)
    history = {n: [] for n in NODES}
    errors = {n: 0 for n in NODES}
    inbox: queue.Queue = queue.Queue()
    client = connect("ecs")
    client.on_message = lambda c, u, m: inbox.put(json.loads(m.payload))
    client.subscribe("micgms/data/+", qos=1)
    client.loop_start()

    while True:
        t0 = time.time()
        for node in NODES:
            while not inbox.empty():
                inbox.get_nowait()
            client.publish(f"micgms/request/{node}", "{}", qos=1)
            try:
                msg = inbox.get(timeout=TIMEOUT_S)
            except queue.Empty:
                msg = None
            values: dict[str, float] = {}
            source = {v: "measured" for v in VARIABLES}
            if msg and "error" not in msg:
                values = msg["values"]
                for v in msg.get("reconstructed", []):
                    source[v] = "MIP"
                errors[node] = 0
            else:
                errors[node] += 1
                missing = msg["failed"] if msg else list(VARIABLES)
                if len(history[node]) >= tsmp.lookback:
                    pred = tsmp.forecast(np.array(history[node]), 1)[0]
                    values = {v: (msg["values"][v] if msg and v not in missing else float(pred[i]))
                              for i, v in enumerate(VARIABLES)}
                    for v in missing:
                        source[v] = "TSMP"
                if errors[node] == 5:
                    print(f"WARNING {node}: 5 consecutive failures, check hardware or link", flush=True)
            if not values:
                continue
            history[node] = (history[node] + [[values[v] for v in VARIABLES]])[-500:]
            now = int(time.time())
            truth = msg.get("truth", {}) if msg else {}
            lines = []
            for v in VARIABLES:
                f = f"value={values[v]:.4f},recovered={int(source[v] != 'measured')}i"
                lines.append(f"{v},node={node},source={source[v]} {f} {now}")
                if v in truth:
                    lines.append(f"{v}_truth,node={node} value={truth[v]:.4f} {now}")
            influx(lines)
        time.sleep(max(0.0, PERIOD_S - (time.time() - t0)))


if __name__ == "__main__":
    main()
