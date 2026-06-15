from __future__ import annotations

import torch
import torch.nn as nn

try:
    from opacus.layers import DPLSTM
except Exception:  # pragma: no cover
    DPLSTM = None


class TrajectoryDiscriminator(nn.Module):
    """Bidirectional LSTM discriminator with hard and sparse-soft inputs."""

    def __init__(
        self,
        num_segments: int,
        seg_emb_dim: int,
        time_emb_dim: int,
        day_emb_dim: int,
        road_emb_dim: int,
        hidden_dim: int,
        num_layers: int,
        dp_compatible: bool = True,
    ) -> None:
        super().__init__()
        self.segment_embedding = nn.Embedding(num_segments, seg_emb_dim)
        self.hour_embedding = nn.Embedding(24, time_emb_dim)
        self.day_embedding = nn.Embedding(7, day_emb_dim)
        encoder_cls = DPLSTM if dp_compatible and DPLSTM is not None else nn.LSTM
        self.encoder = encoder_cls(
            input_size=seg_emb_dim + time_emb_dim + day_emb_dim + road_emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def _classify(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output, _ = self.encoder(x)
        half = output.size(-1) // 2
        features = torch.cat([output[:, -1, :half], output[:, 0, half:]], dim=-1)
        return self.classifier(features).squeeze(-1), features

    def forward(self, segment_ids, hour_sequence, day_sequence, road_embeddings):
        x = torch.cat(
            [
                self.segment_embedding(segment_ids),
                self.hour_embedding(hour_sequence),
                self.day_embedding(day_sequence),
                road_embeddings[segment_ids],
            ],
            dim=-1,
        )
        return self._classify(x)

    def forward_sparse(
        self,
        candidate_ids: torch.Tensor,
        candidate_probs: torch.Tensor,
        hour_sequence: torch.Tensor,
        day_sequence: torch.Tensor,
        road_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        segment = torch.sum(
            candidate_probs.unsqueeze(-1) * self.segment_embedding(candidate_ids), dim=-2
        )
        road = torch.sum(
            candidate_probs.unsqueeze(-1) * road_embeddings[candidate_ids], dim=-2
        )
        x = torch.cat(
            [segment, self.hour_embedding(hour_sequence), self.day_embedding(day_sequence), road],
            dim=-1,
        )
        return self._classify(x)
