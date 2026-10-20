"""Microsoft Azure Predictive Maintenance (Kaggle): clients are machines grouped by model.

Task: binary classification — does the machine fail (any component) within the next
`horizon` hours? Features are hourly telemetry plus hourly error counts.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from fedkg.data.partition import ClientData, Normalizer
from fedkg.data.windows import sliding_windows

TELEMETRY = ["volt", "rotate", "pressure", "vibration"]
ERRORS = [f"error{i}" for i in range(1, 6)]
FEATURES = TELEMETRY + ERRORS
TABLES = ["telemetry", "errors", "failures", "machines", "maint"]


@lru_cache(maxsize=2)
def load_tables(root: str) -> dict[str, pd.DataFrame]:
    d = Path(root) / "azure"
    tables = {}
    for name in TABLES:
        df = pd.read_csv(d / f"PdM_{name}.csv")
        if "datetime" in df:
            df["datetime"] = pd.to_datetime(df["datetime"])
        tables[name] = df
    return tables


def hourly_frame(tables: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    """One row per machine-hour: telemetry, error counts, model and the failure label."""
    err = pd.crosstab([tables["errors"]["datetime"], tables["errors"]["machineID"]], tables["errors"]["errorID"])
    err = err.reindex(columns=ERRORS, fill_value=0).reset_index()
    df = tables["telemetry"].merge(err, on=["datetime", "machineID"], how="left")
    df[ERRORS] = df[ERRORS].fillna(0)
    df = df.merge(tables["machines"][["machineID", "model"]], on="machineID").sort_values(["machineID", "datetime"])

    fails = tables["failures"].groupby("machineID")["datetime"].apply(lambda s: np.sort(s.to_numpy()))
    window = np.timedelta64(horizon, "h")
    labels = np.zeros(len(df), np.float32)
    for mid, idx in df.groupby("machineID").indices.items():
        f = fails.get(mid)
        if f is None:
            continue
        t = df["datetime"].to_numpy()[idx]
        nxt = np.searchsorted(f, t, side="right")  # first failure strictly after t
        has = nxt < len(f)
        labels[idx[has]] = (f[nxt[has]] - t[has] <= window).astype(np.float32)
    df["label"] = labels
    return df.reset_index(drop=True)


def load_client(root: str | Path, model: str, window: int, stride: int, horizon: int, test_fraction: float) -> ClientData:
    df = hourly_frame(load_tables(str(root)), horizon)
    df = df[df["model"] == model].copy()
    cutoff = df["datetime"].quantile(1 - test_fraction)  # temporal split, no look-ahead
    train, test = df[df["datetime"] <= cutoff].copy(), df[df["datetime"] > cutoff].copy()

    norm = Normalizer().fit(train[FEATURES].to_numpy())
    train[FEATURES] = norm.transform(train[FEATURES].to_numpy())
    test[FEATURES] = norm.transform(test[FEATURES].to_numpy())

    X_train, y_train, _ = sliding_windows(train, FEATURES, "label", "machineID", window, stride)
    X_test, y_test, test_ids = sliding_windows(test, FEATURES, "label", "machineID", window, stride)
    return ClientData(
        name=model,
        task="classification",
        feature_names=FEATURES,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        test_ids=test_ids,
        raw_train_bytes=int(train[FEATURES].to_numpy(np.float32).nbytes),
    )
