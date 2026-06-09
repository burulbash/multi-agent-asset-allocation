from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from mas_stock_agents.agents.base import Agent
from mas_stock_agents.market.types import Order


@dataclass
class MeanRevConfig:
    lookback: int
    z_entry: float
    max_qty: int


class MeanReversionTrader(Agent):
    def __init__(self, agent_id: str, cfg: MeanRevConfig):
        super().__init__(agent_id)
        self.cfg = cfg

    def on_step(self, t, obs, portfolio, history) -> List[Order]:
        prices = history["prices"]
        out: List[Order] = []
        for sym in obs.keys():
            series = prices.get(sym, [])
            if len(series) < self.cfg.lookback:
                continue
            w = np.array(series[-self.cfg.lookback:], dtype=float)
            mu = float(w.mean())
            sd = float(w.std() + 1e-9)
            z = float((w[-1] - mu) / sd)
            if abs(z) < self.cfg.z_entry:
                continue
            side = "sell" if z > 0 else "buy"
            score = float(min(1.0, (abs(z) - self.cfg.z_entry) / 3.0 + 0.2))
            qty = int(max(1, round(self.cfg.max_qty * score)))
            out.append(Order(self.agent_id, sym, side, qty, "market", reason="meanrev", score=score))
        return out
