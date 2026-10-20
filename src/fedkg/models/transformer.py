import torch
from torch import nn


class TransformerModel(nn.Module):
    """Minimal Transformer encoder alternative to the LSTM (same input/output contract).

    TODO: untuned — positional embeddings are learned and capped at `max_len` time steps;
    tune d_model/heads/layers before reporting results with it.
    """

    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2,
                 num_heads: int = 4, max_len: int = 512):
        super().__init__()
        self.inp = nn.Linear(n_features, hidden_size)
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden_size))
        layer = nn.TransformerEncoderLayer(hidden_size, num_heads, 2 * hidden_size, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) + self.pos[:, : x.shape[1]]
        return self.head(self.encoder(h).mean(dim=1)).squeeze(-1)
