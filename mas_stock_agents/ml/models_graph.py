from __future__ import annotations

import torch
from torch import nn


class SimilarityGraphLayer(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.scale = d_model ** -0.5

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q(x), self.k(x), self.v(x)
        attn = torch.einsum('bnd,bmd->bnm', q, k) * self.scale
        attn = torch.softmax(attn + 2.0 * adj, dim=-1)
        attn = self.drop(attn)
        return self.out(torch.einsum('bnm,bmd->bnd', attn, v))


class GraphTemporalPredictor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1, dropout: float = 0.1, output_dim: int = 1) -> None:
        super().__init__()
        self.encoder = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.graph = SimilarityGraphLayer(hidden_dim, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        h, _ = self.encoder(x.reshape(B * N, L, F))
        node = h[:, -1, :].reshape(B, N, -1)
        node = self.norm(node + self.graph(node, adj))
        return self.head(node)
