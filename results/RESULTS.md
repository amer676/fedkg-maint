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

# Results — Azure PdM, held-out machine model (model4)

Failure within the next 24 h. Mean ± std over seeds; F1 and PR-AUC: higher is better.

| Experiment | Seeds | F1 | PR-AUC | Positive rate | Communication (MB) |
|---|---|---|---|---|---|
| local | 3 | 0.866 ± 0.008 | 0.943 ± 0.010 | 0.0147 | 0.00 |
| centralized | 3 | 0.883 ± 0.004 | 0.958 ± 0.006 | 0.0147 | 17.16 |
| fedavg | 3 | 0.887 ± 0.003 | 0.975 ± 0.004 | 0.0147 | 13.10 |
| fedprox | 3 | 0.841 ± 0.016 | 0.934 ± 0.021 | 0.0147 | 13.10 |

Local-only models, per client (held-out F1 / own-test F1):

| Client | held-out F1 | own test F1 |
|---|---|---|
| model1 | 0.832 ± 0.018 | 0.911 ± 0.004 |
| model2 | 0.870 ± 0.006 | 0.905 ± 0.007 |
| model3 | 0.896 ± 0.005 | 0.927 ± 0.005 |

# Explanations — KG grounding check

Mean per explanation. `unsupported` = KG entities named that were not in the prompt (hallucination proxy).

| Run | LLM | Units | KG facts | Entities named | Supported | Unsupported | Grounding rate |
|---|---|---|---|---|---|---|---|
| explain | dummy | 3 | yes | 7.3 | 7.3 | 0.0 | 1.00 |
| explain | dummy | 3 | no | 2.3 | 2.3 | 0.0 | 1.00 |
| explain_claude | anthropic (claude-opus-5-5) | 10 | yes | 8.5 | 8.4 | 0.1 | 0.99 |
| explain_claude | anthropic (claude-opus-5-5) | 10 | no | 2.4 | 2.4 | 0.0 | 1.00 |

The dummy LLM echoes its prompt, so its grounding rate is 1.0 by construction.
