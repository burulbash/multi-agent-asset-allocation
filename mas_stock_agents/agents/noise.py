from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from mas_stock_agents.agents.base import Agent
from mas_stock_agents.market.types import Order


@dataclass
class NoiseConfig:
    trade_prob: float
    max_qty: int


class NoiseTrader(Agent):
    def __init__(self, agent_id: str, cfg: NoiseConfig, seed: int):
        super().__init__(agent_id)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def on_step(self, t, obs, portfolio, history) -> List[Order]:
        out: List[Order] = []
        for sym in obs.keys():
            if self.rng.uniform() < self.cfg.trade_prob:
                side = "buy" if self.rng.uniform() < 0.5 else "sell"
                qty = int(self.rng.integers(1, self.cfg.max_qty + 1))
                out.append(Order(self.agent_id, sym, side, qty, "market", reason="noise", score=0.1))
        return out
