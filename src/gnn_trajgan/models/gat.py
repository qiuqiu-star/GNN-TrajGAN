from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4, dropout: float = 0.1, concat: bool = True):
        super().__init__()
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.concat = concat
        self.linear = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        self.attn_src = nn.Parameter(torch.empty(num_heads, out_dim))
        self.attn_dst = nn.Parameter(torch.empty(num_heads, out_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        h = self.linear(x).view(num_nodes, self.num_heads, self.out_dim)
        outputs = []
        for head in range(self.num_heads):
            h_head = h[:, head]
            score = F.leaky_relu(
                (h_head[src] * self.attn_src[head]).sum(-1)
                + (h_head[dst] * self.attn_dst[head]).sum(-1),
                negative_slope=0.2,
            )
            adjacency = torch.sparse_coo_tensor(
                torch.stack([dst, src]), score, (num_nodes, num_nodes), device=x.device
            ).coalesce()
            adjacency = torch.sparse.softmax(adjacency, dim=1)
            if self.training and self.dropout > 0:
                values = F.dropout(adjacency.values(), p=self.dropout, training=True)
                adjacency = torch.sparse_coo_tensor(
                    adjacency.indices(), values, adjacency.size(), device=x.device
                ).coalesce()
            outputs.append(torch.sparse.mm(adjacency, h_head))
        if self.concat:
            return torch.cat(outputs, dim=-1)
        return torch.stack(outputs, dim=0).mean(dim=0)


class GATEncoder(nn.Module):
    def __init__(self, node_feat_dim: int, hidden_dim: int, output_dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layer1 = SparseGATLayer(node_feat_dim, hidden_dim, heads, dropout, concat=True)
        self.layer2 = SparseGATLayer(hidden_dim * heads, output_dim, heads, dropout, concat=False)

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.elu(self.layer1(node_features, edge_index)), edge_index)
