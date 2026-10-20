"""Centralized baseline: pool every training client's (locally normalized) windows into one model.

    python -m fedkg.train_centralized --config configs/centralized.yaml
"""

import numpy as np
import torch

from fedkg.config import cli, get_device, output_dir, save_predictions, set_seed, write_metrics
from fedkg.data.partition import load_partitions, task_of
from fedkg.engine import predict, train
from fedkg.eval.comm_cost import centralized_comm_cost
from fedkg.eval.metrics import compute_metrics
from fedkg.models import build_model


def run(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    device, task, t = get_device(cfg), task_of(cfg), cfg["train"]
    clients, heldout = load_partitions(cfg)
    out = output_dir(cfg)

    X = np.concatenate([c.X_train for c in clients])
    y = np.concatenate([c.y_train for c in clients])
    model = build_model(cfg, heldout.n_features)
    train(model, X, y, task, t["epochs"], t["batch_size"], t["lr"], device, seed=cfg["seed"], log_prefix="[centralized]")

    p_held = predict(model, heldout.X_test, task, device)
    save_predictions(out / "predictions.csv", heldout.test_ids, heldout.y_test, p_held)
    torch.save(model.state_dict(), out / "model.pt")
    metrics = {
        "heldout_client": heldout.name,
        "heldout": compute_metrics(task, heldout.y_test, p_held),
        "per_client": {c.name: {"own_test": compute_metrics(task, c.y_test, predict(model, c.X_test, task, device))}
                       for c in clients},
        "comm_cost": centralized_comm_cost([c.raw_train_bytes for c in clients]),
    }
    print(f"[centralized] heldout {heldout.name}: {metrics['heldout']}")
    write_metrics(cfg, metrics)
    return metrics


def main(argv: list[str] | None = None) -> None:
    run(cli(__doc__.splitlines()[0], argv))


if __name__ == "__main__":
    main()
