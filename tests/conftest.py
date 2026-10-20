"""Tiny synthetic C-MAPSS files so the smoke tests run without downloading anything."""

from pathlib import Path

import numpy as np
import pytest

from fedkg.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _write_fd(d: Path, fd: str, rng: np.random.Generator, n_units: int = 4) -> None:
    train_rows, test_rows, ruls = [], [], []
    for unit in range(1, n_units + 1):
        life = int(rng.integers(40, 70))
        for cycle in range(1, life + 1):
            wear = cycle / life
            train_rows.append([unit, cycle, *rng.normal(0, 1, 3), *(wear + rng.normal(0, 0.1, 21))])
        cut = int(rng.integers(20, life - 5))  # test series stop before failure
        test_rows += [r for r in train_rows if r[0] == unit and r[1] <= cut]
        ruls.append(life - cut)
    np.savetxt(d / f"train_{fd}.txt", train_rows, fmt="%.4f")
    np.savetxt(d / f"test_{fd}.txt", test_rows, fmt="%.4f")
    np.savetxt(d / f"RUL_{fd}.txt", ruls, fmt="%d")


@pytest.fixture
def cfg(tmp_path):
    d = tmp_path / "raw" / "cmapss"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        _write_fd(d, fd, rng)
    return load_config(CONFIGS / "fedavg.yaml", [
        f"data.root={tmp_path / 'raw'}", f"output_root={tmp_path / 'outputs'}",
        "model.hidden_size=8", "model.num_layers=1", "train.epochs=1", "fl.num_rounds=1", "device=cpu",
    ])
