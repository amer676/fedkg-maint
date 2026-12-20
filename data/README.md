# Data

Nothing in `data/` is committed. Downloads land in `data/raw/`.

## NASA C-MAPSS

```bash
make data-cmapss   # or: python scripts/download_data.py --dataset cmapss
```

The script tries two sources in order and writes `train_FD00x.txt`, `test_FD00x.txt` and
`RUL_FD00x.txt` (x = 1..4) to `data/raw/cmapss/`:

1. NASA's PCoE link
   (`https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`).
   As of December 2026 it returns HTTP 403.
2. The Kaggle mirror [`behrad3d/nasa-cmaps`](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps).
   This needs Kaggle credentials (see below) and has not been tested here.

If both fail, copy the 12 files into `data/raw/cmapss/` by hand from any copy of the dataset,
for example from another machine that already has them.

## Microsoft Azure Predictive Maintenance (Kaggle)

Dataset: <https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azurepredictive-maintenance>

1. Log in to kaggle.com and open Settings → API.
2. Provide credentials in one of these ways (the client prints the current options when it fails):
   - Run `kaggle auth login` (browser sign-in, nothing to store).
   - Or generate an API token and put `KAGGLE_API_TOKEN=...` in `.env`, or save it to `~/.kaggle/access_token`.
   - Older clients use a legacy `kaggle.json` in `~/.kaggle/` (`chmod 600` it), or `KAGGLE_USERNAME` / `KAGGLE_KEY` in `.env`.
   - On Colab, upload the token or `kaggle.json`. The notebook has a cell for this.
3. Run `make data-azure`.

Expected files in `data/raw/azure/`: `PdM_telemetry.csv`, `PdM_errors.csv`, `PdM_failures.csv`,
`PdM_machines.csv` and `PdM_maint.csv`.
