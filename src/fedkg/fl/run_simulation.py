"""Federated training in Flower's single-machine simulation (FedAvg / FedProx / FedAvg+DP).

    python -m fedkg.fl.run_simulation --config configs/fedavg.yaml
"""

import os

import torch
from flwr.simulation import run_simulation

from fedkg.config import cli, get_device, output_dir, save_predictions, set_seed, write_metrics
from fedkg.data.partition import client_names, load_client, task_of
from fedkg.engine import predict
from fedkg.eval.comm_cost import fl_comm_cost, model_bytes
from fedkg.fl.client import make_client_app
from fedkg.fl.server import make_server_app
from fedkg.models import build_model


def _backend_config(cfg: dict, num_clients: int) -> dict:
    """Roughly one Ray actor per client; share the GPU between them when there is one."""
    cpus = max(1, (os.cpu_count() or 1) // num_clients)
    resources = {"num_cpus": cpus, "num_gpus": 1.0 / num_clients if get_device(cfg).type == "cuda" else 0.0}
    return {"client_resources": resources}


def run(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    task, device = task_of(cfg), get_device(cfg)
    train_names, heldout_name = client_names(cfg)
    heldout = load_client(cfg, heldout_name)  # only the server-side evaluator touches the held-out client
    history: dict = {"rounds": []}

    run_simulation(
        server_app=make_server_app(cfg, heldout, history),
        client_app=make_client_app(cfg),
        num_supernodes=len(train_names),
        backend_config=_backend_config(cfg, len(train_names)),
    )
    if "final_state_dict" not in history:
        raise RuntimeError("Flower simulation finished without a result — see the Flower log above")

    out = output_dir(cfg)
    model = build_model(cfg, heldout.n_features)
    model.load_state_dict(history["final_state_dict"])
    torch.save(model.state_dict(), out / "model.pt")
    p_held = predict(model, heldout.X_test, task, device)
    save_predictions(out / "predictions.csv", heldout.test_ids, heldout.y_test, p_held)

    final = {k: v for k, v in history["rounds"][-1].items() if k != "round"}
    metrics = {
        "heldout_client": heldout.name,
        "heldout": final,
        "rounds": history["rounds"],
        "client_eval": history["client_eval"],
        "comm_cost": fl_comm_cost(model_bytes(model), len(train_names), cfg["fl"]["num_rounds"]),
        "privacy": history["privacy"],
    }
    print(f"[{cfg['name']}] heldout {heldout.name}: {final}")
    write_metrics(cfg, metrics)
    return metrics


def main(argv: list[str] | None = None) -> None:
    run(cli(__doc__.splitlines()[0], argv))


if __name__ == "__main__":
    main()
