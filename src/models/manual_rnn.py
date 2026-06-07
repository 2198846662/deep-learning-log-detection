import torch
from torch import nn


class ManualRNNClassifier(nn.Module):
    """Manual RNN baseline over event-template id sequences.

    This model intentionally does not use nn.RNN/nn.GRU/nn.LSTM. The recurrent
    update is implemented directly to satisfy the manual baseline requirement.
    """

    def __init__(
        self,
        num_events: int = 30,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(num_events, embedding_dim, padding_idx=0)
        self.input_proj = nn.Linear(embedding_dim, hidden_dim)
        self.hidden_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, events: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(events)
        batch_size, seq_len, _ = embedded.shape
        hidden = embedded.new_zeros(batch_size, self.hidden_dim)

        for step in range(seq_len):
            candidate = torch.tanh(
                self.input_proj(embedded[:, step, :]) + self.hidden_proj(hidden)
            )
            active = (lengths > step).unsqueeze(-1)
            hidden = torch.where(active, candidate, hidden)

        logits = self.classifier(self.dropout(hidden)).squeeze(-1)
        return logits
