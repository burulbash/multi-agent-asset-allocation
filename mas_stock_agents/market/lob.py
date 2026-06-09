from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from mas_stock_agents.market.types import Order, Trade


@dataclass
class Level:
    price: float
    queue: List[Tuple[str, int]]  # (agent_id, qty)


class LimitOrderBook:
    """
    Упрощённый LOB:
    - уровни цен (tick grid),
    - очереди (FIFO) на каждом уровне,
    - matching для market/limit.
    В симуляторе книга перестраивается каждый шаг вокруг mid.
    """

    def __init__(self, tick_size: float):
        self.tick = float(tick_size)
        self.bids: Dict[float, Level] = {}
        self.asks: Dict[float, Level] = {}

    def _round_tick(self, price: float) -> float:
        return round(price / self.tick) * self.tick

    def seed(
        self,
        mid: float,
        spread_bps: float,
        depth_levels: int,
        level_qty: int,
        agent_id: str = "lp",
    ) -> None:
        self.bids.clear()
        self.asks.clear()
        spr = mid * (spread_bps / 10000.0)
        best_bid = self._round_tick(mid - spr / 2)
        best_ask = self._round_tick(mid + spr / 2)

        for i in range(int(depth_levels)):
            pb = self._round_tick(best_bid - i * self.tick)
            pa = self._round_tick(best_ask + i * self.tick)
            self.bids[pb] = Level(price=pb, queue=[(agent_id, int(level_qty))])
            self.asks[pa] = Level(price=pa, queue=[(agent_id, int(level_qty))])

    def best_bid(self) -> float:
        return max(self.bids.keys()) if self.bids else float("nan")

    def best_ask(self) -> float:
        return min(self.asks.keys()) if self.asks else float("nan")

    def add_limit(self, order: Order) -> None:
        assert order.limit_price is not None
        p = self._round_tick(float(order.limit_price))
        book = self.bids if order.side == "buy" else self.asks
        if p not in book:
            book[p] = Level(price=p, queue=[])
        book[p].queue.append((order.agent_id, int(order.qty)))

    def match(
        self,
        time: int,
        symbol: str,
        order: Order,
        commission_bps: float,
        impact_bps: float,
    ) -> List[Trade]:
        trades: List[Trade] = []
        qty_left = int(order.qty)
        if qty_left <= 0:
            return trades

        if order.order_type == "market":
            if order.side == "buy":
                return self._consume_asks(time, symbol, order, qty_left, commission_bps, impact_bps)
            return self._consume_bids(time, symbol, order, qty_left, commission_bps, impact_bps)

        # limit order
        assert order.limit_price is not None
        p_lim = self._round_tick(float(order.limit_price))

        if order.side == "buy":
            while qty_left > 0 and self.asks:
                pa = self.best_ask()
                if pa > p_lim:
                    break
                qty_left, new_trades = self._consume_level(
                    time, symbol, order, qty_left, side="buy", price=pa, level=self.asks[pa],
                    commission_bps=commission_bps, impact_bps=impact_bps
                )
                trades += new_trades
                if not self.asks[pa].queue:
                    del self.asks[pa]
            if qty_left > 0:
                self.add_limit(Order(**{**order.__dict__, "qty": qty_left}))
        else:
            while qty_left > 0 and self.bids:
                pb = self.best_bid()
                if pb < p_lim:
                    break
                qty_left, new_trades = self._consume_level(
                    time, symbol, order, qty_left, side="sell", price=pb, level=self.bids[pb],
                    commission_bps=commission_bps, impact_bps=impact_bps
                )
                trades += new_trades
                if not self.bids[pb].queue:
                    del self.bids[pb]
            if qty_left > 0:
                self.add_limit(Order(**{**order.__dict__, "qty": qty_left}))

        return trades

    def _consume_asks(self, time, symbol, order, qty_left, commission_bps, impact_bps) -> List[Trade]:
        trades: List[Trade] = []
        while qty_left > 0 and self.asks:
            pa = self.best_ask()
            qty_left, new_trades = self._consume_level(
                time, symbol, order, qty_left, side="buy", price=pa, level=self.asks[pa],
                commission_bps=commission_bps, impact_bps=impact_bps
            )
            trades += new_trades
            if not self.asks[pa].queue:
                del self.asks[pa]
        return trades

    def _consume_bids(self, time, symbol, order, qty_left, commission_bps, impact_bps) -> List[Trade]:
        trades: List[Trade] = []
        while qty_left > 0 and self.bids:
            pb = self.best_bid()
            qty_left, new_trades = self._consume_level(
                time, symbol, order, qty_left, side="sell", price=pb, level=self.bids[pb],
                commission_bps=commission_bps, impact_bps=impact_bps
            )
            trades += new_trades
            if not self.bids[pb].queue:
                del self.bids[pb]
        return trades

    def _consume_level(self, time, symbol, order, qty_left, side, price, level, commission_bps, impact_bps):
        trades: List[Trade] = []
        base_price = float(price)

        while qty_left > 0 and level.queue:
            maker_id, maker_qty = level.queue[0]
            take = min(qty_left, maker_qty)
            maker_qty -= take
            qty_left -= take

            impact = base_price * (impact_bps / 10000.0) * (0.2 + 0.8 * (take / 50.0))
            exec_price = base_price + impact if side == "buy" else base_price - impact
            commission = abs(exec_price * take) * (commission_bps / 10000.0)

            trades.append(
                Trade(
                    time=int(time),
                    symbol=symbol,
                    price=float(exec_price),
                    qty=int(take),
                    side=side,
                    agent_id=order.agent_id,
                    commission=float(commission),
                    impact=float(abs(impact)),
                    reason=order.reason,
                )
            )

            if maker_qty == 0:
                level.queue.pop(0)
            else:
                level.queue[0] = (maker_id, maker_qty)

        return qty_left, trades
