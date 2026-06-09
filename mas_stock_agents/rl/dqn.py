from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mas_stock_agents.rl.replay import ReplayBatch


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DQNAgent:
    state_dim: int
    action_dim: int
    hidden_dim: int = 128
    gamma: float = 0.99
    lr: float = 1e-3
    tau: float = 0.01
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.device_t = torch.device("cuda" if self.device == "cuda" and torch.cuda.is_available() else "cpu")
        self.online = QNetwork(self.state_dim, self.action_dim, self.hidden_dim).to(self.device_t)
        self.target = QNetwork(self.state_dim, self.action_dim, self.hidden_dim).to(self.device_t)
        self.target.load_state_dict(self.online.state_dict())
        self.optim = torch.optim.Adam(self.online.parameters(), lr=self.lr)
        self.epsilon = self.epsilon_start

    def act(self, state: np.ndarray, rng: np.random.Generator, greedy: bool = False) -> int:
        if not greedy and rng.uniform() < self.epsilon:
            return int(rng.integers(0, self.action_dim))
        with torch.no_grad():
            x = torch.tensor(state[None, :], dtype=torch.float32, device=self.device_t)
            return int(torch.argmax(self.online(x), dim=1).item())

    def update(self, batch: ReplayBatch) -> dict[str, float]:
        state = torch.tensor(batch.state, dtype=torch.float32, device=self.device_t)
        action = torch.tensor(batch.action, dtype=torch.long, device=self.device_t)
        reward = torch.tensor(batch.reward, dtype=torch.float32, device=self.device_t)
        next_state = torch.tensor(batch.next_state, dtype=torch.float32, device=self.device_t)
        done = torch.tensor(batch.done, dtype=torch.float32, device=self.device_t)

        q_value = self.online(state).gather(1, action[:, None]).squeeze(1)
        with torch.no_grad():
            target = reward + self.gamma * (1.0 - done) * self.target(next_state).max(dim=1).values

        loss = torch.nn.functional.smooth_l1_loss(q_value, target)
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optim.step()

        for target_param, online_param in zip(self.target.parameters(), self.online.parameters(), strict=True):
            target_param.data.mul_(1.0 - self.tau).add_(self.tau * online_param.data)

        return {
            "loss": float(loss.item()),
            "q_mean": float(q_value.mean().item()),
            "target_mean": float(target.mean().item()),
        }

    def step_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online": self.online.state_dict(),
                "target": self.target.state_dict(),
                "epsilon": self.epsilon,
            },
            target,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device_t)
        self.online.load_state_dict(checkpoint["online"])
        self.target.load_state_dict(checkpoint.get("target", checkpoint["online"]))
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
