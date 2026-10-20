"""Sequence models. All map (batch, window, features) -> (batch,)."""

from torch import nn

from fedkg.models.lstm import LSTMModel
from fedkg.models.transformer import TransformerModel


def build_model(cfg: dict, n_features: int) -> nn.Module:
    m = cfg["model"]
    kwargs = dict(hidden_size=m["hidden_size"], num_layers=m["num_layers"], dropout=m["dropout"])
    if m["name"] == "lstm":
        return LSTMModel(n_features, **kwargs)
    if m["name"] == "transformer":
        return TransformerModel(n_features, **kwargs)
    raise ValueError(f"unknown model {m['name']!r}")
