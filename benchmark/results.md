# Results

Results reported in the paper: K. Bouali et al., *MICGMS: A distributed edge intelligence framework for fault-tolerant greenhouse microclimate monitoring*, Results in Engineering 32 (2026) 114349, [doi:10.1016/j.rineng.2026.114349](https://doi.org/10.1016/j.rineng.2026.114349). Table numbers refer to the paper; supplementary tables are in its online material.

Data: public greenhouse dataset (Kaggle, 10-min sampling, 3 March to 3 July 2021). Chronological split: training to 9 June 2021, validation to 21 June, test to 3 July.

## 1. MIP: rebuilding one lost sensor at the node (Table 5)

Hold-out set, originally observed targets only. Stochastic models: mean ± SD over five seeds.

| Variable | Selected model | R² | MAE | RMSE | NRMSE | Best baseline (R²) |
|---|---|---|---|---|---|---|
| Temperature (°C) | MLP | 0.892 ± 0.015 | 2.51 | 3.47 | 0.065 | k-NN (0.779) |
| Relative humidity (%) | LightGBM | 0.856 ± 0.001 | 3.41 | 4.31 | 0.092 | k-NN (0.776) |
| Illuminance (lx) | LightGBM | 0.659 ± 0.003 | 1767 | 3346 | 0.105 | k-NN (0.685) |
| eCO₂ (ppm) | MLP | 0.617 ± 0.057 | 136 | 220 | 0.082 | k-NN (0.280) |
| TVOC (ppb) | SVR | 0.854 | 151 | 243 | 0.043 | LR (0.870) |

Models were selected by day-grouped cross-validated R² inside the training data, never on the test set. Illuminance and TVOC show that a simple baseline can match the selected model.

## 2. TSMP: one-step (10 min) forecasting at the edge (Table 6)

Test set, macro-averaged over the five variables, mean of five seeds.

| Model | Look-back | R² | NRMSE | WAPE (%) | Parameters |
|---|---|---|---|---|---|
| Persistence | — | 0.926 | 0.0340 | 7.4 | — |
| Seasonal naive | — | 0.151 | 0.1312 | 27.2 | — |
| LSTM | 6 | 0.925 | 0.0326 | 8.0 | 69,253 |
| GRU | 24 | 0.926 | 0.0325 | 8.1 | 13,957 |
| L-TransNet | 24 | 0.926 | 0.0327 | 8.9 | 118,213 |
| TSMixer | 6 | 0.842 | 0.0455 | 13.4 | 1,075 |

No learned model beat persistence overall. Gains were real for temperature (MAE −22 %) and humidity (MAE −31 to −32 %), and persistence was better for eCO₂.

## 3. Recovery against outage duration (Table 7)

Mean NRMSE over the lost variables. Bold: best estimate per scenario and duration. Interpolation uses data after the gap, so it is an offline reference only.

| Lost | Estimate | 10 min | 1 h | 2 h | 6 h | 12 h | 24 h |
|---|---|---|---|---|---|---|---|
| One sensor | Persistence | 0.045 | 0.053 | 0.068 | 0.129 | 0.188 | 0.208 |
| | Interpolation (offline) | **0.033** | **0.043** | **0.046** | **0.067** | 0.121 | 0.183 |
| | Seasonal naive | 0.173 | 0.164 | 0.161 | 0.140 | 0.128 | 0.131 |
| | **MIP** | 0.142 | 0.131 | 0.119 | 0.098 | **0.091** | **0.093** |
| Three sensors | Persistence | **0.023** | 0.062 | 0.079 | **0.131** | 0.178 | 0.185 |
| | Seasonal naive | 0.138 | 0.132 | 0.136 | 0.144 | **0.137** | **0.130** |
| | **TSMP** LSTM (6) | 0.024 | **0.047** | **0.065** | 0.240 | 0.855 | 1.562 |
| | **TSMP** L-TransNet (24) | 0.024 | 0.061 | 0.090 | 0.735 | 1.778 | 2.504 |
| Whole node | Persistence | **0.027** | **0.061** | **0.087** | 0.148 | 0.193 | 0.199 |
| | Seasonal naive | 0.157 | 0.153 | 0.148 | **0.139** | **0.128** | **0.127** |
| | **TSMP** LSTM (6) | 0.033 | 0.076 | 0.108 | 0.480 | 1.779 | 2.259 |
| | **TSMP** L-TransNet (24) | 0.029 | 0.070 | 0.112 | 1.172 | 2.340 | 3.091 |

**Takeaways.** Among the online estimates, MIP beats the last value from about 6 h of single-sensor outage. It beats the offline interpolation reference from about 12 h. TSMP helps only during the first 1 to 2 hours of a multi-sensor loss. After that, persistence and the previous day's value are more reliable than recursive forecasts.

## 4. Fault detection and recovery (Table 8)

Test period, 900 drift, 900 offset and 400 stuck-value events injected.

| Fault | Detector | Detected (%) | Median delay (min) | MAE reduction by recovery (%) |
|---|---|---|---|---|
| Stuck value | Rule | 50 | 10 | 10 |
| | Rule + MIP residual | 52 | 10 | 9 |
| Offset | Rule | 49 | 0 | 37 |
| | Rule + MIP residual | 56 | 0 | 48 |
| Drift | Rule | 48 | 360 | 18 |
| | Rule + MIP residual | 60 | 300 | 25 |

About half of the faults escape the rule-based detector. Adding the MIP residual raises detection and makes recovery more effective, at the cost of more false alarms (2.0 against 0.98 alarm episodes per day).

## 5. Cost on embedded hardware (Tables 9 and 10)

**MIP on the node** (Raspberry Pi 4, Cortex-A72, one thread, scikit-learn):

| Variable | Model | Latency (ms) | RAM loaded (MB) | File |
|---|---|---|---|---|
| Temperature | MLP | 2.17 | 6.2 | 629 kB |
| Relative humidity | LightGBM | 2.52 | 6.6 | 3.0 MB |
| Illuminance | LightGBM | 2.63 | 9.8 | 4.8 MB |
| eCO₂ | MLP | 2.06 | 5.6 | 170 kB |
| TVOC | SVR | 3.86 | 5.9 | 615 kB |

**TSMP at the edge** (Raspberry Pi 5, Cortex-A76, one thread, ONNX Runtime):

| Model | Look-back | Latency (ms) | 6 h recursive, 36 steps (ms) | File |
|---|---|---|---|---|
| LSTM | 6 | 0.30 | 12.2 | 275 kB |
| L-TransNet | 24 | 1.59 | 60.4 | 484 kB |
| TSMixer | 6 | 0.13 | 5.3 | 9 kB |

Note that cost is not always tied to accuracy. For eCO₂, a random forest gave a higher hold-out R² (0.745) but needed 46.6 ms, 379 MB of RAM and 187 MB on disk. The selected MLP needs 2.06 ms, 5.6 MB and 170 kB.

## 6. System latency on the prototype (Tables 11 to 13)

| Measure | Normal operation | With recovery |
|---|---|---|
| Node: acquire, validate, package (median) | 10.3 ms | 36 to 40 ms with MIP (MLP, SVR); 154 to 188 ms with LightGBM |
| Edge: request to stored (median) | 49.0 ms | 60.9 ms with MIP |
| System: edge plus cloud (median) | 220 ms | 159 ms with TSMP |
| Node to coordinator delivery | 1000 of 1000 requests answered (lab, single node at 4 m) | |

All latencies are far below the 10-minute sampling period. Load the models at startup: the first call takes 1.6 to 1.7 s.

---

## Reproducing with this repository

`python -m benchmark.outage --csv data/<file>.csv` writes `benchmark/results_local.md` with the same outage comparison, using the `micgms` package. That package re-implements the methods with default hyperparameters, so numbers will be close to the paper's but not identical. The exact paper pipeline is in `notebooks/`.
