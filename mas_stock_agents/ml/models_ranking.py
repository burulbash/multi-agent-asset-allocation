from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class MultiTaskTabularRanker(nn.Module):
    def __init__(self, input_dim: int, horizons: Sequence[int], hidden_dim: int = 192, dropout: float = 0.1) -> None:
        super().__init__()
        self.horizons = [int(h) for h in horizons]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.score_heads = nn.ModuleDict({str(h): nn.Linear(hidden_dim, 1) for h in self.horizons})
        self.direction_heads = nn.ModuleDict({str(h): nn.Linear(hidden_dim, 1) for h in self.horizons})

    def forward(self, x: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        b, n, f = x.shape
        h = self.encoder(x.reshape(b * n, f)).reshape(b, n, -1)
        scores = {str(k): head(h).squeeze(-1) for k, head in self.score_heads.items()}
        directions = {str(k): head(h).squeeze(-1) for k, head in self.direction_heads.items()}
        return {"scores": scores, "directions": directions}


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]]  # type: ignore[index]


class MultiTaskTemporalRanker(nn.Module):
    def __init__(
        self,
        input_dim: int,
        horizons: Sequence[int],
        d_model: int = 96,
        nhead: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.horizons = [int(h) for h in horizons]
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.score_heads = nn.ModuleDict({str(h): nn.Linear(d_model, 1) for h in self.horizons})
        self.direction_heads = nn.ModuleDict({str(h): nn.Linear(d_model, 1) for h in self.horizons})

    def encode_nodes(self, x: torch.Tensor) -> torch.Tensor:
        b, n, seq_len, f = x.shape
        z = self.proj(x.reshape(b * n, seq_len, f))
        h = self.encoder(self.pos(z))
        return self.norm(h[:, -1, :]).reshape(b, n, -1)

    def forward(self, x: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        node = self.encode_nodes(x)
        scores = {str(k): head(node).squeeze(-1) for k, head in self.score_heads.items()}
        directions = {str(k): head(node).squeeze(-1) for k, head in self.direction_heads.items()}
        return {"scores": scores, "directions": directions}


class DenseGraphLayer(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_proj = nn.Linear(d_model, d_model)
        self.neigh_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, node: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        agg = torch.bmm(adj / deg, node)
        out = F.gelu(self.self_proj(node) + self.neigh_proj(agg))
        return self.norm(node + self.drop(out))


class MultiTaskGraphTemporalRanker(nn.Module):
    def __init__(
        self,
        input_dim: int,
        horizons: Sequence[int],
        d_model: int = 96,
        nhead: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.temporal = MultiTaskTemporalRanker(input_dim, horizons, d_model=d_model, nhead=nhead, layers=layers, dropout=dropout)
        self.graph = DenseGraphLayer(d_model, dropout=dropout)
        self.horizons = [int(h) for h in horizons]
        self.score_heads = nn.ModuleDict({str(h): nn.Linear(d_model, 1) for h in self.horizons})
        self.direction_heads = nn.ModuleDict({str(h): nn.Linear(d_model, 1) for h in self.horizons})

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        node = self.temporal.encode_nodes(x)
        node = self.graph(node, adj)
        scores = {str(k): head(node).squeeze(-1) for k, head in self.score_heads.items()}
        directions = {str(k): head(node).squeeze(-1) for k, head in self.direction_heads.items()}
        return {"scores": scores, "directions": directions}
