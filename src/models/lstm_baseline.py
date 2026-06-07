import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMBaseline(nn.Module):
    """PyTorch LSTM baseline over event-template id sequences."""

    def __init__(
        self,
        num_events: int = 30,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(num_events, embedding_dim, padding_idx=0)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )
        output_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(output_dim, 1)

    def forward(self, events: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(events)
        lengths_cpu = lengths.detach().cpu()
        packed = pack_padded_sequence(
            embedded,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)

        if self.bidirectional:
            last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        else:
            last_hidden = hidden[-1]

        logits = self.classifier(self.dropout(last_hidden)).squeeze(-1)
        return logits
