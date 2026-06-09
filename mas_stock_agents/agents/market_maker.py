from __future__ import annotations

from dataclasses import dataclass
from typing import List

from mas_stock_agents.agents.base import Agent
from mas_stock_agents.market.types import Order


@dataclass
class MarketMakerConfig:
    max_inventory_abs: int
    quote_depth_levels: int
    quote_level_qty: int
    inventory_skew_bps: float


class MarketMaker(Agent):
    """Ликвидити-провайдер: выставляет лимитные заявки; сдвиг цены от инвентаря."""

    def __init__(self, agent_id: str, cfg: MarketMakerConfig):
        super().__init__(agent_id)
        self.cfg = cfg

    def on_step(self, t, obs, portfolio, history) -> List[Order]:
        out: List[Order] = []
        pos = portfolio["positions"]
        tick = float(portfolio["tick_size"])

        for sym, o in obs.items():
            inv = int(pos.get(sym, 0))
            mid = float(o["mid"])
            skew = (inv / max(1, self.cfg.max_inventory_abs)) * (self.cfg.inventory_skew_bps / 10000.0) * mid
            mm_mid = mid - skew

            for i in range(int(self.cfg.quote_depth_levels)):
                bid = mm_mid - (i + 1) * tick
                ask = mm_mid + (i + 1) * tick
                out.append(
                    Order(
                        agent_id=self.agent_id,
                        symbol=sym,
                        side="buy",
                        qty=int(self.cfg.quote_level_qty),
                        order_type="limit",
                        limit_price=float(bid),
                        reason="mm_quote",
                        score=0.02,
                    )
                )
                out.append(
                    Order(
                        agent_id=self.agent_id,
                        symbol=sym,
                        side="sell",
                        qty=int(self.cfg.quote_level_qty),
                        order_type="limit",
                        limit_price=float(ask),
                        reason="mm_quote",
                        score=0.02,
                    )
                )

        return out
