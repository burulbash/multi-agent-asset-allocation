from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from mas_stock_agents.market.lob import LimitOrderBook
from mas_stock_agents.market.types import Order, Trade


@dataclass
class MarketParams:
    tick_size: float
    base_spread_bps: float
    depth_levels: int
    level_qty: int
    commission_bps: float
    impact_bps: float


class Market:
    """Дискретный рынок по данным; в каждом шаге используется LOB с очередями."""

    def __init__(self, data: pd.DataFrame, params: MarketParams):
        self.data = data
        self.params = params
        self._times = sorted(self.data["time"].unique().tolist())
        self._symbols = sorted(self.data["symbol"].unique().tolist())
        self._idx = 0
        self._by_time = {t: g.set_index("symbol") for t, g in self.data.groupby("time")}
        self._lob = {s: LimitOrderBook(params.tick_size) for s in self._symbols}

    @property
    def symbols(self) -> List[str]:
        return list(self._symbols)

    def has_next(self) -> bool:
        return self._idx < len(self._times)

    def current_time(self) -> int:
        return int(self._times[self._idx])

    def get_obs(self) -> Dict[str, Dict[str, float]]:
        t = self.current_time()
        frame = self._by_time[t]
        obs: Dict[str, Dict[str, float]] = {}
        for s in self._symbols:
            row = frame.loc[s]
            obs[s] = {
                "mid": float(row["close"]),
                "ret": float(row["ret"]),
                "vol_est": float(row["vol_est"]),
            }
            if "yield" in frame.columns and pd.notna(row.get("yield", float("nan"))):
                obs[s]["yield"] = float(row["yield"])
            if "coupon" in frame.columns and pd.notna(row.get("coupon", float("nan"))):
                obs[s]["coupon"] = float(row["coupon"])
        return obs

    def build_books(self, obs: Dict[str, Dict[str, float]]) -> None:
        for s in self._symbols:
            mid = float(obs[s]["mid"])
            self._lob[s].seed(
                mid=mid,
                spread_bps=self.params.base_spread_bps,
                depth_levels=self.params.depth_levels,
                level_qty=self.params.level_qty,
                agent_id="lp",
            )

    def process_orders(self, orders: List[Order]) -> List[Trade]:
        t = self.current_time()
        trades: List[Trade] = []
        orders_sorted = sorted([o for o in orders if o.qty > 0], key=lambda o: (-o.score, o.agent_id))
        for o in orders_sorted:
            trades.extend(
                self._lob[o.symbol].match(
                    time=t,
                    symbol=o.symbol,
                    order=o,
                    commission_bps=self.params.commission_bps,
                    impact_bps=self.params.impact_bps,
                )
            )
        return trades

    def step(self) -> None:
        self._idx += 1
