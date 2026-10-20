# Data

Nothing in `data/` is committed. Downloads land in `data/raw/`.

## NASA C-MAPSS (no account needed)

```bash
make data-cmapss   # or: python scripts/download_data.py --dataset cmapss
```

This downloads the files from NASA's PCoE mirror
(`https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`)
and writes `train_FD00x.txt`, `test_FD00x.txt` and `RUL_FD00x.txt` to `data/raw/cmapss/`.

## Microsoft Azure Predictive Maintenance (Kaggle)

Dataset: <https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azurepredictive-maintenance>

1. Log in to kaggle.com, go to Settings → API, and click **Create New Token**.
2. Provide the credentials in one of two ways:
   - Save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`.
   - Or put `KAGGLE_USERNAME=...` and `KAGGLE_KEY=...` in `.env`.
   - On Colab, upload `kaggle.json` and move it to `~/.kaggle/`. The notebook has a cell for this.
3. Run `make data-azure`.

Expected files in `data/raw/azure/`: `PdM_telemetry.csv`, `PdM_errors.csv`, `PdM_failures.csv`,
`PdM_machines.csv` and `PdM_maint.csv`.
