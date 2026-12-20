# Results — C-MAPSS, held-out factory FD004

Mean ± std over seeds. RMSE / NASA score: lower is better. Communication = total MB exchanged.

| Experiment | Seeds | RMSE | NASA score | MAE | Communication (MB) | ε (δ=1e-5) |
|---|---|---|---|---|---|---|
| local | 3 | 48.54 ± 1.02 | 620619.47 ± 124865.22 | 39.87 ± 0.51 | 0.00 | — |
| centralized | 3 | 28.02 ± 1.89 | 7479.02 ± 3450.62 | 21.69 ± 1.28 | 9.51 | — |
| fedavg | 3 | 38.93 ± 2.52 | 96200.99 ± 79654.28 | 30.69 ± 1.76 | 14.02 | — |
| fedprox | 3 | 37.54 ± 2.43 | 96977.17 ± 63447.70 | 29.84 ± 1.53 | 14.02 | — |
| fedavg_dp | 3 | 48.42 ± 8.88 | 52396.22 ± 55379.82 | 40.68 ± 6.46 | 14.02 | 654.86 ± 0.00 |
| fedavg_dp_z0.01 | 1 | 40.47 | 168042.03 | 32.97 | 14.02 | 55111.78 |
| fedavg_dp_z0.5 | 1 | 82.06 | 52669172.17 | 69.19 | 14.02 | 48.80 |

## Significance (FedAvg vs. each baseline)

| Comparison | Mean RMSE diff (across seeds) | Per-unit Wilcoxon p (seed 0, n units) |
|---|---|---|
| fedavg − local | -9.61 | FD001: 8.44e-05, FD002: 2.31e-05, FD003: 1.29e-05 |
| fedavg − centralized | +10.91 | 5.84e-06 (n=248) |
| fedavg − fedprox | +1.39 | 0.989 (n=248) |
| fedavg − fedavg_dp | -9.49 | 5.08e-20 (n=248) |
| fedavg − fedavg_dp_z0.01 | -3.88 | 0.0732 (n=248) |
| fedavg − fedavg_dp_z0.5 | -45.47 | 6.36e-27 (n=248) |

## Local-only models, per client (held-out FD004 RMSE)

| Client | RMSE | own test RMSE |
|---|---|---|
| FD001 | 49.40 ± 1.74 | 14.50 ± 0.60 |
| FD002 | 43.08 ± 0.04 | 43.51 ± 0.09 |
| FD003 | 53.16 ± 1.41 | 14.95 ± 0.68 |

![Held-out RMSE per round](rounds.png)
