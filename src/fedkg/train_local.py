"""Local-only baseline: every training client fits its own model on its own data.

    python -m fedkg.train_local --config configs/local.yaml
"""

import numpy as np

from fedkg.config import cli, get_device, output_dir, save_predictions, set_seed, write_metrics
from fedkg.data.partition import load_partitions, task_of
from fedkg.engine import predict, train
from fedkg.eval.metrics import compute_metrics
from fedkg.models import build_model


def run(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    device, task, t = get_device(cfg), task_of(cfg), cfg["train"]
    clients, heldout = load_partitions(cfg)
    out = output_dir(cfg)

    per_client = {}
    for c in clients:
        set_seed(cfg["seed"])
        model = build_model(cfg, c.n_features)
        train(model, c.X_train, c.y_train, task, t["epochs"], t["batch_size"], t["lr"], device,
              seed=cfg["seed"], log_prefix=f"[local {c.name}]")
        p_held = predict(model, heldout.X_test, task, device)
        save_predictions(out / f"predictions_{c.name}.csv", heldout.test_ids, heldout.y_test, p_held)
        per_client[c.name] = {
            "own_test": compute_metrics(task, c.y_test, predict(model, c.X_test, task, device)),
            "heldout": compute_metrics(task, heldout.y_test, p_held),
        }
        print(f"[local {c.name}] heldout {heldout.name}: {per_client[c.name]['heldout']}")

    keys = next(iter(per_client.values()))["heldout"].keys()
    heldout_mean = {k: float(np.mean([r["heldout"][k] for r in per_client.values()])) for k in keys}
    metrics = {"heldout_client": heldout.name, "heldout": heldout_mean, "per_client": per_client,
               "comm_cost": {"bytes_down": 0, "bytes_up": 0, "total_mb": 0.0}}
    write_metrics(cfg, metrics)
    return metrics


def main(argv: list[str] | None = None) -> None:
    run(cli(__doc__.splitlines()[0], argv))


if __name__ == "__main__":
    main()
