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
| LLM explanations | explanations with vs. without KG facts; providers: Anthropic, OpenAI-compatible (incl. Ollama), dummy | minimal working version (explanation quality isn't scored yet) |
| Azure PdM (failure within 24 h classification) | loader, labels, per-model clients, KG | written; **only tested on synthetic data so far** (Kaggle credentials needed) |
| Transformer model | small encoder | untuned |

## Setup

```bash
git clone https://github.com/amer676/fedkg-maint.git && cd fedkg-maint
python3.11 -m venv .venv && source .venv/bin/activate
make install          # pip install -r requirements.txt && pip install -e .
cp .env.example .env  # only needed for LLM providers / Kaggle
make data-cmapss      # NASA C-MAPSS into data/raw/cmapss (no account needed)
```

The Azure dataset needs Kaggle credentials. See [data/README.md](data/README.md), then run `make data-azure`.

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
```

To override any config value, use `ARGS`:
`make fedavg ARGS="--set fl.num_rounds=20 seed=1 name=fedavg_s1"`.
Configs live in [configs/](configs/). Each experiment file is merged on top of `base.yaml`.

To test significance between two runs on the same held-out units:

```bash
python -m fedkg.eval.significance outputs/fedavg/predictions.csv outputs/centralized/predictions.csv
```

To use a real LLM, set `llm.provider` in [configs/explain.yaml](configs/explain.yaml) to
`anthropic`, `openai` or `ollama` and put the key in `.env`.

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
