from __future__ import annotations

import torch
from torch import nn


class CommitteeMLP(nn.Module):
    def __init__(self, market_dim: int, expert_dim: int, n_experts: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(market_dim + expert_dim * n_experts, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_experts)
        )

    def forward(self, market_x: torch.Tensor, expert_x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([market_x, expert_x.flatten(start_dim=1)], dim=1))


class CommitteeAttentionMoE(nn.Module):
    def __init__(self, market_dim: int, expert_dim: int, n_experts: int, d_model: int = 96, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.expert_proj = nn.Linear(expert_dim, d_model)
        self.market_query = nn.Sequential(nn.Linear(market_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout))
        self.local_head = nn.Linear(d_model, 1)
        self.global_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_experts))

    def forward(self, market_x: torch.Tensor, expert_x: torch.Tensor) -> torch.Tensor:
        tokens = self.expert_proj(expert_x)
        q = self.market_query(market_x).unsqueeze(1)
        attn_out, _ = self.attn(q, tokens, tokens, need_weights=False)
        ctx = self.ff(attn_out.squeeze(1))
        return self.local_head(tokens).squeeze(-1) + self.global_head(ctx)
