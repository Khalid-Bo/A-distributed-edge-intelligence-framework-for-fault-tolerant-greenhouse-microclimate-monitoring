**Synthetic data, for checking the pipeline only. These are not the paper results. Run with the Kaggle CSV to reproduce the paper.**

Test period: 2024-02-06 00:00:00 to 2024-02-09 23:50:00, 200 random outages per duration.

### Single-sensor outage (MAE)

| Variable | Outage | MIP | Last value | Interpolation (offline) |
|---|---|---|---|---|
| temperature (°C) | 10 min | 0.361 | 0.581 | 0.465 |
| temperature (°C) | 1 h | 0.368 | 0.902 | 0.444 |
| temperature (°C) | 2 h | 0.349 | 1.59 | 0.524 |
| temperature (°C) | 6 h | 0.349 | 3.99 | 1.63 |
| temperature (°C) | 12 h | 0.346 | 6.36 | 3.69 |
| temperature (°C) | 24 h | 0.342 | 6.25 | 6.2 |
| humidity (%) | 10 min | 1.04 | 1.79 | 1.52 |
| humidity (%) | 1 h | 1.12 | 2.15 | 1.56 |
| humidity (%) | 2 h | 1.18 | 2.99 | 1.76 |
| humidity (%) | 6 h | 1.14 | 6.17 | 2.88 |
| humidity (%) | 12 h | 1.16 | 9.57 | 5.85 |
| humidity (%) | 24 h | 1.15 | 10.3 | 10.1 |
| illuminance (lx) | 10 min | 545 | 672 | 411 |
| illuminance (lx) | 1 h | 583 | 1.52e+03 | 595 |
| illuminance (lx) | 2 h | 608 | 2.95e+03 | 845 |
| illuminance (lx) | 6 h | 611 | 7.1e+03 | 2.84e+03 |
| illuminance (lx) | 12 h | 609 | 1.28e+04 | 7.21e+03 |
| illuminance (lx) | 24 h | 608 | 1.21e+04 | 1.21e+04 |
| eco2 (ppm) | 10 min | 9.02 | 25.3 | 19.8 |
| eco2 (ppm) | 1 h | 10.1 | 34 | 19.9 |
| eco2 (ppm) | 2 h | 10.6 | 56.6 | 24.7 |
| eco2 (ppm) | 6 h | 11.2 | 143 | 63.7 |
| eco2 (ppm) | 12 h | 11.1 | 240 | 151 |
| eco2 (ppm) | 24 h | 10.5 | 239 | 238 |
| tvoc (ppb) | 10 min | 2.73 | 5.01 | 4.36 |
| tvoc (ppb) | 1 h | 2.53 | 6.34 | 4.47 |
| tvoc (ppb) | 2 h | 2.55 | 8.95 | 4.76 |
| tvoc (ppb) | 6 h | 2.59 | 22 | 9.8 |
| tvoc (ppb) | 12 h | 2.66 | 36.1 | 21.6 |
| tvoc (ppb) | 24 h | 2.6 | 35.5 | 35.8 |

### Whole-node outage, all five variables (LSTM, look-back 6): NRMSE averaged over variables

| Outage | TSMP | Persistence | Seasonal naive |
|---|---|---|---|
| 10 min | 0.0367 | 0.0413 | 0.0755 |
| 1 h | 0.0616 | 0.0699 | 0.0851 |
| 2 h | 0.1006 | 0.1064 | 0.0845 |
| 6 h | 0.2430 | 0.2366 | 0.0937 |
| 12 h | 0.4045 | 0.4258 | 0.0997 |
| 24 h | 0.5093 | 0.4307 | 0.0950 |
