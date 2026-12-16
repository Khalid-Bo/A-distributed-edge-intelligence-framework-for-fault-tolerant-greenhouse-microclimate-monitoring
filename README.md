# MICGMS: fault-tolerant monitoring with distributed edge intelligence

**A failed sensor should not blind a monitoring system.** MICGMS recovers lost sensor data at the layer that has the information to do it. The sensor node rebuilds one lost sensor from its other sensors, and the edge coordinator forecasts several lost sensors, or a whole lost node, from its history. It also tells you when a simple estimate is better, so you never trust a model longer than it deserves.

This repository is the open implementation of:

> K. Bouali, H. Benzzine, H. Essamri, M. N. Srifi, A. Bajit. **MICGMS: A distributed edge intelligence framework for fault-tolerant greenhouse microclimate monitoring.** *Results in Engineering* 32 (2026) 114349. [doi:10.1016/j.rineng.2026.114349](https://doi.org/10.1016/j.rineng.2026.114349)

The testbed is a greenhouse (temperature, humidity, illuminance, eCO₂, TVOC). The pattern applies to any sensor network where several sensors share a space: buildings, factories, cold rooms, water facilities.

## How it works

```mermaid
flowchart LR
  subgraph Mist["Mist layer: sensor node (MMN)"]
    S[DHT22 · BH1750 · CCS811] --> E[ESP32, FreeRTOS]
    E -- I2C --> M[Cortex-A72 master]
    M --> R{3 rules:<br/>availability, hard range,<br/>plausible range}
    R -- 1 sensor failed --> MIP[MIP: rebuild it from<br/>the other 4 sensors]
  end
  subgraph Edge["Edge layer: coordinator (ECS)"]
    Q[Request each node] --> C{Answer?}
    C -- several sensors failed<br/>or no answer --> T[TSMP: forecast from<br/>the node's history]
  end
  MIP -- MQTT, JSON --> Q
  R -- several failed: error --> Q
  Edge -- encrypted --> Cloud[(Cloud: storage,<br/>model training)]
```

| Failure | Where it is handled | Method | Models |
|---|---|---|---|
| One sensor of a node | Node (mist) | **MIP**, intercorrelation-based prediction | LR and k-NN baselines; DT, SVR, RF, MLP, LightGBM, XGBoost; the best is chosen by day-grouped cross-validation |
| Several sensors of a node | Edge | **TSMP**, time-series forecasting | LSTM, GRU, L-TransNet (LSTM + one Transformer encoder block) |
| Whole node or link lost | Edge | **TSMP**, recursive forecasting | Same; warning after 5 consecutive failures |

## Results from the paper

Evaluated on a public greenhouse dataset with injected stuck, offset and drift faults, and outages from 10 minutes to 24 hours.

| Finding | Value |
|---|---|
| MIP accuracy on the hold-out (R²) | 0.62 to 0.89, depending on the variable |
| MIP inference time on a Raspberry Pi 4 | 2 to 4 ms |
| MIP beats the last observed value | From about 6 h of single-sensor outage |
| MIP beats linear interpolation | From about 12 h of single-sensor outage |
| TSMP useful for several lost sensors | Up to about 2 h; simple baselines are better after that |
| One-step (10 min) forecasting | No learned model beat persistence overall (macro-R² 0.926 for both) |
| Rule-based detector | Found about half of the injected faults |
| Latency on the prototype | Node 10 to 190 ms, edge 49 to 61 ms, whole system 160 to 220 ms (sampling period: 10 min) |

Full tables (accuracy, recovery by outage duration, detection, cost on Raspberry Pi 4 and 5, latency): [benchmark/results.md](benchmark/results.md).

The honest takeaway: learned recovery pays off for long single-sensor outages; for short gaps and one-step forecasts, simple estimates are hard to beat. That is why every benchmark in this repository keeps those baselines.

## Quick start

### 1. Live demo with Docker

The first build downloads PyTorch (CPU), so allow a few minutes.

```bash
git clone https://github.com/Khalid-Bo/A-distributed-edge-intelligence-framework-for-fault-tolerant-greenhouse-microclimate-monitoring.git
cd A-distributed-edge-intelligence-framework-for-fault-tolerant-greenhouse-microclimate-monitoring
docker compose up --build
```

Open http://localhost:3000. For each variable, the dashboard shows the measured values, the values rebuilt by **MIP** on the node and the values forecast by **TSMP** at the edge, against the ground truth. The node cycles through a normal period, a lost temperature sensor, two lost gas sensors and a node outage. Without a CSV, the demo uses synthetic greenhouse data.

### 2. Reproduce on the paper's dataset

Download *Greenhouse Sensor Data - 10 minute interval* from [Kaggle](https://www.kaggle.com/datasets/marcelboonman/greenhouse-sensor-data-10-minute-interval) into `data/`, then:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m scripts.train --csv data/<file>.csv --tsmp LSTM --lookback 6
python -m benchmark.outage --csv data/<file>.csv
```

To run the live demo on it: `CSV=/app/data/<file>.csv docker compose up --build`.

## Repository layout

| Path | Contents |
|---|---|
| `micgms/data.py` | Dataset loader, chronological split, synthetic data |
| `micgms/detect.py` | Mist-layer validation rules (availability, hard range, plausible range, stuck) |
| `micgms/mip.py` | MIP: per-variable regressors with cross-validated model selection |
| `micgms/tsmp.py` | TSMP: LSTM, GRU and L-TransNet in PyTorch; persistence and seasonal naive baselines |
| `micgms/faults.py` | Fault injection: outage, stuck, offset, drift |
| `services/` | Node (mist) and coordinator (edge) services over MQTT, request-driven |
| `benchmark/` | Paper results (`results.md`) and the outage-duration benchmark (`outage.py`) |
| `firmware/esp32/` | ESP32 node firmware (DHT22, BH1750, CCS811; I2C slave; light sleep) |
| `firmware/master/` | Master-board reader: wakes the ESP32, reads and checks each frame |
| `notebooks/` | The full notebook used for the paper (preprocessing, tuning, statistics, figures) |
| `grafana/`, `mosquitto/` | Dashboard and broker configuration |

## Run it on the real node

The node has an ESP32 that reads the sensors and a Linux master board (Cortex-A72) that runs MIP.

1. Flash `firmware/esp32/micgms_node/micgms_node.ino` (Arduino IDE, board *ESP32 Dev Module*; libraries Adafruit CCS811, BH1750, DHT sensor library).
2. Wire the ESP32 slave bus (GPIO21 SDA, GPIO22 SCL) to the master's I2C bus 1, and master BCM 17 to ESP32 GPIO4 (wake line).
3. On the master: `pip install smbus2 gpiozero`, then run the node service with `SOURCE=i2c python -m services.node`.

Each I2C frame is 24 bytes: five float32 values, a status byte (which sensor failed), a sequence number and a CRC16. A failed sensor is sent as NaN with its status bit set, so the availability rule catches it and MIP takes over.

## Differences from the paper's code

- The paper's own code is in `notebooks/`. The `micgms/` package re-implements the methods for deployment: TSMP models are in PyTorch with the same structure as the paper's Keras models, and hyperparameters default to mid-range values of the paper's search space. Pass your tuned values (`--units`, `--layers`, `--heads`, `--ff-dim`, `--dropout`) to match the paper.
- TSMixer and the ablation variants are not included yet.
- The cloud layer (MongoDB, ECIES encryption) is not part of the demo.

## Roadmap

- [ ] Tuned hyperparameters and TSMixer
- [ ] TLS and authentication on MQTT; OPC UA output for industrial systems
- [ ] Cloud bridge (AWS IoT Core) and model retraining in the cloud
- [ ] Several nodes, with cross-node reconstruction

## Citation

```bibtex
@article{bouali2026micgms,
  title   = {MICGMS: A distributed edge intelligence framework for fault-tolerant greenhouse microclimate monitoring},
  author  = {Bouali, Khalid and Benzzine, Hamza and Essamri, Hicham and Srifi, Mohamed Nabil and Bajit, Abderrahim},
  journal = {Results in Engineering},
  volume  = {32},
  pages   = {114349},
  year    = {2026},
  doi     = {10.1016/j.rineng.2026.114349}
}
```

## Licence

Code: MIT. The paper is open access under CC BY-NC-ND 4.0. Laboratory of Advanced Systems Engineering, Ibn Tofail University, Kenitra, Morocco.
