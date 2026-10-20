"""FedAvg / FedProx from Flower, optionally wrapped with central DP."""

import math

from flwr.serverapp.strategy import FedAvg, FedProx, Strategy

from fedkg.privacy.dp import wrap_with_dp


def build_strategy(cfg: dict, num_clients: int) -> Strategy:
    fl = cfg["fl"]
    n = max(1, math.ceil(fl["fraction_train"] * num_clients))
    common = dict(fraction_train=fl["fraction_train"], fraction_evaluate=1.0, min_train_nodes=n,
                  min_evaluate_nodes=num_clients, min_available_nodes=num_clients)
    if cfg["privacy"]["enabled"]:
        common["weighted_by_key"] = "unit-weight"  # Flower's DP accounting requires equal client weights
    if fl["strategy"] == "fedavg":
        strategy = FedAvg(**common)
    elif fl["strategy"] == "fedprox":
        # FedProx sends `proximal-mu` to clients; the proximal term itself is applied in engine.train.
        strategy = FedProx(**common, proximal_mu=fl["proximal_mu"])
    else:
        raise ValueError(f"unknown strategy {fl['strategy']!r}")

    if cfg["privacy"]["enabled"]:
        if fl["fraction_train"] < 1.0:
            raise ValueError("the DP accountant here assumes every client trains every round (fraction_train=1)")
        strategy = wrap_with_dp(strategy, cfg["privacy"], num_clients)
    return strategy
