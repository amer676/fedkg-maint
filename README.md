# FedKG-Maint: Privacy-Preserving Predictive Maintenance

Federated learning across simulated factories for predictive maintenance, plus a maintenance
knowledge graph (KG) and an LLM that explains predictions using the model's output and retrieved KG facts.
One privacy mechanism is included: differential privacy on client updates.

| Part | What it does | Status |
|---|---|---|
| C-MAPSS RUL regression (FD001–FD003 train, FD004 held out) | load → per-client normalization → windows → LSTM | **runs end to end** |
| Baselines | local-only, centralized | **runs** |
| Federated learning (Flower simulation) | FedAvg, FedProx | **runs** |
| Privacy | central DP: server-side clipping + Gaussian noise, with an ε accountant | **runs** (Opacus DP-SGD helper is included but not wired in) |
| Metrics | RMSE, NASA score, F1, PR-AUC, communication cost, paired significance tests | **runs** |
| KG | shared schema, one local graph per client, retrieval of nearby facts | minimal working version |
| LLM explanations | explanations with vs. without KG facts, scored by an automatic KG grounding check; providers: Anthropic, OpenAI-compatible (incl. Ollama), dummy | **runs** (reported with Claude Opus 5.5 and the offline dummy) |
| Azure PdM (failure within 24 h classification) | loader, labels, per-model clients, KG | **runs** on the real data (Kaggle credentials needed to download) |
| Transformer model | small encoder | untuned |

## Setup

```bash
git clone https://github.com/amer676/fedkg-maint.git && cd fedkg-maint
python3.11 -m venv .venv && source .venv/bin/activate
make install          # pip install -r requirements.txt && pip install -e .
cp .env.example .env  # only needed for LLM providers / Kaggle
make data-cmapss      # C-MAPSS into data/raw/cmapss (NASA link, then a Kaggle mirror)
```

NASA's C-MAPSS link returned HTTP 403 in December 2026. The script then tries a Kaggle mirror, which needs
Kaggle credentials, or you can copy the files in by hand. The Azure dataset always needs Kaggle credentials.
See [data/README.md](data/README.md).

## Run experiments

Each run writes `outputs/<experiment>/metrics.json`. FL and centralized runs also save
`model.pt` and per-sample `predictions.csv`.

```bash
make local        # each client alone
make central      # pooled data (upper bound)
make fedavg
make fedprox
make fedavg_dp    # FedAvg + central DP (reports epsilon)
make explain      # LLM explanations for the fedavg model (provider: dummy by default)
make test         # smoke tests on synthetic data
make results      # everything above over 3 seeds + a DP sweep + explanations, then results/RESULTS.md
```

`make deliverables` (after `pip install -r requirements-docs.txt`) rebuilds the figures in `results/figures/`, the slides,
the report and the discussion guide from `outputs/`, writing them to `../Deliverables/`.

`make results` (`scripts/run_all.sh`) names runs `<experiment>_s<seed>`; set `SEEDS="0 1 2 3 4"` for more seeds.
On one RTX 4060 the whole suite takes under 5 minutes.

To override any config value, use `ARGS`:
`make fedavg ARGS="--set fl.num_rounds=20 seed=1 name=fedavg_s1"`.
Configs live in [configs/](configs/). Each experiment file is merged on top of `base.yaml`.

To test significance between two runs on the same held-out units:

```bash
python -m fedkg.eval.significance outputs/fedavg/predictions.csv outputs/centralized/predictions.csv
```

To use a real LLM, set `llm.provider` in [configs/explain.yaml](configs/explain.yaml) to
`anthropic`, `openai` or `ollama` and put the key in `.env`.

## Results

C-MAPSS, trained on FD001–FD003 and tested on the unseen factory FD004. RMSE in cycles, mean ± std over 3 seeds.
Full tables, significance tests and per-client results are in [results/RESULTS.md](results/RESULTS.md).

| Method | FD004 RMSE | Data exchanged | ε (δ = 1e-5) |
|---|---|---|---|
| Local-only (each factory alone) | 48.54 ± 1.02 | none | — |
| FedAvg | 38.93 ± 2.52 | 14.0 MB of weights | — |
| FedProx (μ = 0.01) | 37.54 ± 2.43 | 14.0 MB of weights | — |
| FedAvg + DP (z = 0.1) | 48.42 ± 8.88 | 14.0 MB of weights | 655 |
| Centralized (pooled raw data) | 28.02 ± 1.89 | 9.5 MB of raw data | — |

- FedAvg beats every local-only model (Wilcoxon p < 1e-4 on per-engine errors) and closes about half of the gap to
  centralized training. FedProx vs. FedAvg is not significant (p = 0.99).
- With only 3 clients, client-level DP gives no useful guarantee: z = 0.5 reaches ε ≈ 49 but RMSE 82.

**Azure PdM** (failure within the next 24 h, held-out machine model `model4`, 1.5% positive windows, 3 seeds):

| Method | F1 | PR-AUC | Data exchanged |
|---|---|---|---|
| Local-only (avg of 3 models) | 0.866 ± 0.008 | 0.943 ± 0.010 | none |
| FedAvg | 0.887 ± 0.003 | 0.975 ± 0.004 | 13.1 MB of weights |
| FedProx (μ = 0.01) | 0.841 ± 0.016 | 0.934 ± 0.021 | 13.1 MB of weights |
| Centralized | 0.883 ± 0.004 | 0.958 ± 0.006 | 17.2 MB of raw data |

Here FedAvg matches centralized training: the Azure machine models differ far less than the C-MAPSS subsets.

**Explanations** (10 FD004 engines, Claude Opus 5.5): with KG facts, an explanation names 8.5 KG entities on average,
99% of them present in its evidence; without KG facts it names 2.4. The one unsupported entity was the failure mode
"HPC degradation": correct domain knowledge, but retrieval (capped at 12 facts) had not passed it in.

![Held-out RMSE per round](results/rounds.png)

## Google Colab

Open [notebooks/colab_quickstart.ipynb](notebooks/colab_quickstart.ipynb) in Colab. Choose
Runtime → Change runtime type → GPU, then run all cells. The notebook clones the repo, installs it,
downloads C-MAPSS and runs one FedAvg experiment.

## Layout

```
configs/            one YAML per experiment (+ base.yaml defaults)
scripts/            download_data.py
src/fedkg/
  data/             cmapss.py, azure.py, partition.py (clients, held-out client, per-client scaler), windows.py
  models/           lstm.py, transformer.py
  fl/               client.py, server.py, strategies.py, run_simulation.py
  privacy/          dp.py
  kg/               schema.py, build.py, retrieve.py
  llm/              base.py, anthropic_llm.py, openai_compat.py, explain.py
  eval/             metrics.py, comm_cost.py, significance.py
  engine.py         shared train / predict loops
  train_local.py, train_centralized.py
tests/              smoke tests
```

## Design notes

- **No shared raw data.** Each client fits its z-score scaler on its own training rows, and each
  simulated Flower client loads only its own files.
- **Held-out factory.** FD004 is never trained on. The server scores the global model on its test
  units after every round, using the standard protocol: the last window of each unit, with true RUL capped at 125.
- **Matched compute.** By default, local/centralized `train.epochs` (10) = `fl.num_rounds` × `fl.local_epochs`.
- **DP.** `DifferentialPrivacyServerSideFixedClipping` clips each update to `clipping_norm` and adds
  noise with std `noise_multiplier · clipping_norm / n_clients`. Aggregation is unweighted under DP, as the accountant requires.
  The defaults are a starting point. Tune them before you report ε.
- Fixed seeds everywhere (`seed` in config). FL clients use `seed + 1000·round + client_id`.
