import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class FusionLogAnomalyModel(nn.Module):
    """Fusion model using template sequence, time intervals, counts, and latency."""

    def __init__(
        self,
        num_events: int = 30,
        embedding_dim: int = 64,
        template_hidden_dim: int = 128,
        time_hidden_dim: int = 64,
        count_hidden_dim: int = 64,
        fusion_hidden_dim: int = 128,
        dropout: float = 0.2,
        use_time: bool = True,
        use_count: bool = True,
        use_latency: bool = True,
    ) -> None:
        super().__init__()
        self.use_time = use_time
        self.use_count = use_count
        self.use_latency = use_latency

        self.embedding = nn.Embedding(num_events, embedding_dim, padding_idx=0)
        self.template_lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=template_hidden_dim,
            batch_first=True,
        )

        self.time_encoder = nn.Sequential(
            nn.Conv1d(1, time_hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(time_hidden_dim, time_hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.count_encoder = nn.Sequential(
            nn.Linear(29, count_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(count_hidden_dim, count_hidden_dim),
            nn.ReLU(),
        )

        fusion_dim = template_hidden_dim
        if use_time:
            fusion_dim += time_hidden_dim
        if use_count:
            fusion_dim += count_hidden_dim
        if use_latency:
            fusion_dim += 1

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, 1),
        )

    def encode_template(self, events: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(events)
        packed = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.template_lstm(packed)
        return hidden[-1]

    def encode_time(self, time_intervals: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = (
            torch.arange(time_intervals.shape[1], device=time_intervals.device)[None, :]
            < lengths[:, None]
        )
        encoded = self.time_encoder(time_intervals.unsqueeze(1)).transpose(1, 2)
        encoded = encoded.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        return encoded.max(dim=1).values

    def forward(
        self,
        events: torch.Tensor,
        lengths: torch.Tensor,
        time_intervals: torch.Tensor,
        event_counts: torch.Tensor,
        latency: torch.Tensor,
    ) -> torch.Tensor:
        features = [self.encode_template(events, lengths)]

        if self.use_time:
            features.append(self.encode_time(time_intervals, lengths))

        if self.use_count:
            features.append(self.count_encoder(event_counts))

        if self.use_latency:
            features.append(latency)

        fused = torch.cat(features, dim=-1)
        return self.classifier(fused).squeeze(-1)
