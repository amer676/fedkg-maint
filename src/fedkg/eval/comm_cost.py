"""Communication cost in bytes: model exchange for FL vs. shipping raw data for centralized training."""

from torch import nn


def model_bytes(model: nn.Module) -> int:
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def fl_comm_cost(param_bytes: int, clients_per_round: int, num_rounds: int) -> dict[str, float]:
    """Each round every sampled client downloads the global model and uploads its update."""
    down = up = param_bytes * clients_per_round * num_rounds
    return {"bytes_down": down, "bytes_up": up, "total_mb": (down + up) / 1e6, "model_bytes": param_bytes}


def centralized_comm_cost(raw_bytes_per_client: list[int]) -> dict[str, float]:
    up = sum(raw_bytes_per_client)
    return {"bytes_down": 0, "bytes_up": up, "total_mb": up / 1e6}
