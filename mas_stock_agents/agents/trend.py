from __future__ import annotations

from dataclasses import dataclass
from typing import List

from mas_stock_agents.agents.base import Agent
from mas_stock_agents.market.types import Order


@dataclass
class TrendConfig:
    lookback: int
    max_qty: int


class TrendFollower(Agent):
    def __init__(self, agent_id: str, cfg: TrendConfig):
        super().__init__(agent_id)
        self.cfg = cfg

    def on_step(self, t, obs, portfolio, history) -> List[Order]:
        prices = history["prices"]
        out: List[Order] = []
        for sym in obs.keys():
            series = prices.get(sym, [])
            if len(series) < self.cfg.lookback + 1:
                continue
            mom = (series[-1] / series[-self.cfg.lookback]) - 1.0
            score = float(min(1.0, abs(mom) * 8.0))
            if score < 0.15:
                continue
            side = "buy" if mom > 0 else "sell"
            qty = int(max(1, round(self.cfg.max_qty * score)))
            out.append(Order(self.agent_id, sym, side, qty, "market", reason="trend", score=score))
        return out
