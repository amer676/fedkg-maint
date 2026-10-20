"""NASA C-MAPSS turbofan data: each sub-dataset FD001–FD004 acts as one factory (client)."""

from pathlib import Path

import numpy as np
import pandas as pd

from fedkg.data.partition import ClientData, Normalizer
from fedkg.data.windows import last_windows, sliding_windows

SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"s_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]
FEATURES = SETTINGS + SENSORS


def read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df.astype({"unit": int, "cycle": int})


def load_fd(root: str | Path, fd: str, rul_cap: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test tables with a capped RUL column added to both."""
    d = Path(root) / "cmapss"
    train = read_table(d / f"train_{fd}.txt")
    last = train.groupby("unit")["cycle"].transform("max")
    train["rul"] = (last - train["cycle"]).clip(upper=rul_cap)

    test = read_table(d / f"test_{fd}.txt")
    final_rul = np.atleast_1d(np.loadtxt(d / f"RUL_{fd}.txt"))  # true RUL after each unit's last test cycle
    last = test.groupby("unit")["cycle"].transform("max")
    test["rul"] = (final_rul[test["unit"].to_numpy() - 1] + last - test["cycle"]).clip(upper=rul_cap)
    return train, test


def load_client(root: str | Path, fd: str, window: int, stride: int, rul_cap: int) -> ClientData:
    train, test = load_fd(root, fd, rul_cap)
    # Normalization stats come from this client's own training rows only — nothing is shared.
    norm = Normalizer().fit(train[FEATURES].to_numpy())
    train[FEATURES] = norm.transform(train[FEATURES].to_numpy())
    test[FEATURES] = norm.transform(test[FEATURES].to_numpy())

    X_train, y_train, _ = sliding_windows(train, FEATURES, "rul", "unit", window, stride)
    X_test, y_test, test_ids = last_windows(test, FEATURES, "rul", "unit", window)
    return ClientData(
        name=fd,
        task="regression",
        feature_names=FEATURES,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        test_ids=test_ids,
        raw_train_bytes=int(train[FEATURES].to_numpy(np.float32).nbytes),
    )
