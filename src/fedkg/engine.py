"""Training / inference loops shared by the local, centralized and federated runs."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(seed))


def loss_fn(task: str) -> nn.Module:
    return nn.MSELoss() if task == "regression" else nn.BCEWithLogitsLoss()


def train(model: nn.Module, X: np.ndarray, y: np.ndarray, task: str, epochs: int, batch_size: int, lr: float,
          device: torch.device, seed: int = 0, proximal_mu: float = 0.0, log_prefix: str | None = None) -> float:
    """Adam training; returns the mean loss of the last epoch.

    With `proximal_mu > 0` this is FedProx's local objective: the loss gets
    mu/2 * ||w - w_global||^2, where w_global are the weights the model started from.
    """
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = loss_fn(task)
    global_params = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else None
    loader = make_loader(X, y, batch_size, shuffle=True, seed=seed)
    epoch_loss = float("nan")
    for epoch in range(epochs):
        total, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            if global_params is not None:
                loss = loss + proximal_mu / 2 * sum((p - g).pow(2).sum() for p, g in zip(model.parameters(), global_params))
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        epoch_loss = total / n
        if log_prefix:
            print(f"{log_prefix} epoch {epoch + 1}/{epochs} loss={epoch_loss:.4f}")
    return epoch_loss


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, task: str, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    """RUL estimates for regression, failure probabilities for classification."""
    model.to(device).eval()
    outs = [model(torch.from_numpy(X[i:i + batch_size]).to(device)).cpu() for i in range(0, len(X), batch_size)]
    out = torch.cat(outs)
    return (torch.sigmoid(out) if task == "classification" else out).numpy()
