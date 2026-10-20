"""Differential privacy on client model updates.

Used by the FL runs (configs/fedavg_dp.yaml): Flower's central-DP wrapper. The server
clips every client's update to `clipping_norm` (L2) and adds Gaussian noise with
std = noise_multiplier * clipping_norm / num_sampled_clients to the aggregate. Flower's
accountant then reports the cumulative client-level (epsilon, delta).

Alternative (not wired in): local DP-SGD with Opacus, which gives example-level DP inside each
client. `make_private_local` shows how; it needs the model built with `dp_compatible=True`
(Opacus' DPLSTM).
"""

from flwr.serverapp import NeighboringRelation, PrivacyConfig, RdpAccountant, SamplingMethod
from flwr.serverapp.strategy import DifferentialPrivacyServerSideFixedClipping, Strategy


def wrap_with_dp(strategy: Strategy, privacy_cfg: dict, num_clients: int) -> DifferentialPrivacyServerSideFixedClipping:
    accountant = RdpAccountant(PrivacyConfig(
        target_delta=privacy_cfg["delta"],
        population_size=num_clients,
        neighboring_relation=NeighboringRelation.ADD_OR_REMOVE_ONE,
        sampling_method=SamplingMethod.NO_AMPLIFICATION,  # every client participates every round
    ))
    return DifferentialPrivacyServerSideFixedClipping(
        strategy,
        noise_multiplier=privacy_cfg["noise_multiplier"],
        clipping_norm=privacy_cfg["clipping_norm"],
        num_sampled_clients=num_clients,
        accountant=accountant,
    )


def privacy_spent(strategy) -> dict[str, float] | None:
    accountant = getattr(strategy, "accountant", None)
    if accountant is None:
        return None
    spent = accountant.get_privacy_spent()
    return {"epsilon": float(spent.epsilon), "delta": float(spent.delta)}


def make_private_local(model, optimizer, loader, noise_multiplier: float, max_grad_norm: float):
    """Wrap one client's training with Opacus DP-SGD (example-level DP). Returns (engine, model, optimizer, loader)."""
    from opacus import PrivacyEngine

    engine = PrivacyEngine()
    model, optimizer, loader = engine.make_private(
        module=model, optimizer=optimizer, data_loader=loader,
        noise_multiplier=noise_multiplier, max_grad_norm=max_grad_norm,
    )
    return engine, model, optimizer, loader
