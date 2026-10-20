"""Client split: which clients train, which one is held out, and loading one client's data."""

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass
class ClientData:
    name: str
    task: str                  # "regression" (RUL) or "classification" (failure within N hours)
    feature_names: list[str]
    X_train: np.ndarray        # (N, window, F) float32
    y_train: np.ndarray        # (N,)
    X_test: np.ndarray
    y_test: np.ndarray
    test_ids: np.ndarray       # unit / machine id of each test sample
    raw_train_bytes: int       # size of the raw training table (what centralizing would upload)

    @property
    def n_features(self) -> int:
        return self.X_train.shape[-1]


class Normalizer:
    """Z-score scaler fitted on one client's own training rows."""

    def fit(self, x: np.ndarray) -> "Normalizer":
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0)
        self.std[self.std < 1e-8] = 1.0  # constant sensors (common in FD001/FD003)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def client_names(cfg: dict) -> tuple[list[str], str]:
    d = cfg["data"][cfg["data"]["dataset"]]
    return list(d["train_clients"]), d["heldout_client"]


def task_of(cfg: dict) -> str:
    return "regression" if cfg["data"]["dataset"] == "cmapss" else "classification"


@lru_cache(maxsize=4)
def _load_cached(data_json: str, name: str) -> ClientData:
    data = json.loads(data_json)
    if data["dataset"] == "cmapss":
        from fedkg.data import cmapss

        c = data["cmapss"]
        return cmapss.load_client(data["root"], name, c["window"], c["stride"], c["rul_cap"])
    if data["dataset"] == "azure":
        from fedkg.data import azure

        a = data["azure"]
        return azure.load_client(data["root"], name, a["window"], a["stride"], a["horizon"], a["test_fraction"])
    raise ValueError(f"unknown dataset {data['dataset']!r}")


def load_client(cfg: dict, name: str) -> ClientData:
    """Load one client's data. Each client only ever touches its own files."""
    return _load_cached(json.dumps(cfg["data"], sort_keys=True), name)


def load_partitions(cfg: dict) -> tuple[list[ClientData], ClientData]:
    train_names, heldout = client_names(cfg)
    return [load_client(cfg, n) for n in train_names], load_client(cfg, heldout)
