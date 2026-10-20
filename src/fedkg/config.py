"""Plain-YAML configs, seeding, devices and result files shared by every experiment."""

import argparse
import copy
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load `path` merged on top of `base.yaml` from the same folder, then apply `key.sub=value` overrides.

    Relative data/output paths are resolved against the current directory here, so the config
    can be shipped to Flower's simulated clients (separate processes) without ambiguity.
    """
    path = Path(path)
    base_path = path.parent / "base.yaml"
    cfg = yaml.safe_load(base_path.read_text()) if base_path.exists() and path != base_path else {}
    cfg = _merge(cfg, yaml.safe_load(path.read_text()) or {})
    for item in overrides or []:
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    cfg["data"]["root"] = str(Path(cfg["data"]["root"]).resolve())
    cfg["output_root"] = str(Path(cfg["output_root"]).resolve())
    return cfg


def cli(description: str, argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="experiment YAML in configs/")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args(argv)
    return load_config(args.config, args.set)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(cfg: dict) -> torch.device:
    if cfg.get("device", "auto") == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg["device"])


def output_dir(cfg: dict) -> Path:
    out = Path(cfg["output_root"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_metrics(cfg: dict, metrics: dict) -> Path:
    """Write outputs/<name>/metrics.json (metrics + the exact config that produced them)."""
    path = output_dir(cfg) / "metrics.json"
    payload = {
        "experiment": cfg["name"],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **metrics,
        "config": cfg,
    }
    path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"[{cfg['name']}] metrics -> {path}")
    return path


def save_predictions(path: Path, ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Per-sample predictions, used for paired significance tests between experiments."""
    pd.DataFrame({"id": ids, "y_true": y_true, "y_pred": y_pred}).to_csv(path, index=False)
