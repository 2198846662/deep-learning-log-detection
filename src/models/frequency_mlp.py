import torch
from torch import nn


class FrequencyMLP(nn.Module):
    """Baseline classifier using only E1-E29 event occurrence features."""

    def __init__(
        self,
        input_dim: int = 29,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, event_counts: torch.Tensor) -> torch.Tensor:
        return self.net(event_counts).squeeze(-1)
