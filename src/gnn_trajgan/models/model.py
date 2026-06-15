from __future__ import annotations

import torch
import torch.nn as nn

from gnn_trajgan.models.discriminator import TrajectoryDiscriminator
from gnn_trajgan.models.gat import GATEncoder
from gnn_trajgan.models.generator import TrajectoryGenerator


class GNNTrajGAN(nn.Module):
    VALID_VARIANTS = {"full", "without_gat", "without_attention"}

    def __init__(
        self,
        num_segments: int,
        neighbor_ids: torch.Tensor,
        neighbor_mask: torch.Tensor,
        config: dict,
        variant: str = "full",
        dp_compatible: bool = True,
    ) -> None:
        super().__init__()
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(self.VALID_VARIANTS)}")
        self.variant = variant
        road_dim = int(config["road_emb_dim"])
        if variant in {"full", "without_attention"}:
            self.gat_encoder = GATEncoder(
                int(config["node_feat_dim"]),
                int(config["gat_hidden_dim"]),
                road_dim,
                int(config["gat_heads"]),
                float(config.get("gat_dropout", 0.1)),
            )
            self.topology_embedding = None
        else:
            self.gat_encoder = None
            self.topology_embedding = nn.Embedding(num_segments, road_dim)

        self.generator = TrajectoryGenerator(
            num_segments=num_segments,
            seg_emb_dim=int(config["seg_emb_dim"]),
            time_emb_dim=int(config["time_emb_dim"]),
            day_emb_dim=int(config["day_emb_dim"]),
            road_emb_dim=road_dim,
            hidden_dim=int(config["lstm_hidden_dim"]),
            num_layers=int(config["gen_lstm_layers"]),
            neighbor_ids=neighbor_ids,
            neighbor_mask=neighbor_mask,
            use_attention=variant != "without_attention",
        )
        self.discriminator = TrajectoryDiscriminator(
            num_segments=num_segments,
            seg_emb_dim=int(config["seg_emb_dim"]),
            time_emb_dim=int(config["time_emb_dim"]),
            day_emb_dim=int(config["day_emb_dim"]),
            road_emb_dim=road_dim,
            hidden_dim=int(config["lstm_hidden_dim"]),
            num_layers=int(config["dis_lstm_layers"]),
            dp_compatible=dp_compatible,
        )

    def road_embeddings(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.gat_encoder is not None:
            return self.gat_encoder(node_features, edge_index)
        return self.topology_embedding.weight
