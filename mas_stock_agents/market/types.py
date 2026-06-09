from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

Side = Literal["buy", "sell"]
OrderType = Literal["market", "limit"]


@dataclass
class Order:
    agent_id: str
    symbol: str
    side: Side
    qty: int
    order_type: OrderType
    limit_price: Optional[float] = None
    reason: str = "signal"
    score: float = 1.0


@dataclass
class Trade:
    time: int
    symbol: str
    price: float
    qty: int
    side: Side
    agent_id: str
    commission: float
    impact: float
    reason: str
