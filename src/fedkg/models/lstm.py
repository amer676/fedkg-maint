import torch
from torch import nn


class LSTMModel(nn.Module):
    """Many-to-one LSTM: (batch, window, features) -> one value per sequence.

    The output is the RUL estimate (regression) or a failure logit (classification).
    `dp_compatible=True` swaps in Opacus' DPLSTM, which supports per-sample gradients.
    """

    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2,
                 dp_compatible: bool = False):
        super().__init__()
        if dp_compatible:
            from opacus.layers import DPLSTM as rnn_cls
        else:
            rnn_cls = nn.LSTM
        self.lstm = rnn_cls(n_features, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(), nn.Linear(hidden_size // 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)
