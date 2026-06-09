from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from mas_stock_agents.agents.base import Agent
from mas_stock_agents.market.types import Order


@dataclass
class EnsembleConfig:
    warmup_steps: int
    max_qty: int
    learning_rate: float
    weight_floor: float


class EnsembleAgent(Agent):
    """Коллективное решение: агрегирует market-сигналы от стратегий с online-весами."""

    def __init__(self, agent_id: str, cfg: EnsembleConfig, seed: int):
        super().__init__(agent_id)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.weights: Dict[str, float] = {}

    def _init(self, reasons: List[str]) -> None:
        if self.weights:
            return
        w = 1.0 / max(1, len(reasons))
        for r in reasons:
            self.weights[r] = w

    def update(self, perf_by_reason: Dict[str, float]) -> None:
        if not perf_by_reason:
            return

        for r in perf_by_reason.keys():
            if r not in self.weights:
                self.weights[r] = 0.1

        for r in list(self.weights.keys()):
            p = float(perf_by_reason.get(r, 0.0))
            self.weights[r] *= float(np.exp(self.cfg.learning_rate * p))

        for r in list(self.weights.keys()):
            self.weights[r] = max(self.cfg.weight_floor, self.weights[r])

        s = sum(self.weights.values()) + 1e-12
        for r in list(self.weights.keys()):
            self.weights[r] /= s

    def on_step(self, t, obs, portfolio, history) -> List[Order]:
        pool: List[Order] = history.get("orders_pool", [])
        if not pool:
            return []

        reasons = sorted(set(o.reason for o in pool if o.order_type == "market"))
        self._init(reasons)

        by_key: Dict[Tuple[str, str], float] = {}
        for o in pool:
            if o.order_type != "market":
                continue
            w = self.weights.get(o.reason, 0.0)
            key = (o.symbol, o.side)
            by_key[key] = by_key.get(key, 0.0) + w * float(o.score)

        out: List[Order] = []
        for sym in obs.keys():
            buy = by_key.get((sym, "buy"), 0.0)
            sell = by_key.get((sym, "sell"), 0.0)
            net = buy - sell
            if abs(net) < 0.05:
                continue
            side = "buy" if net > 0 else "sell"
            score = float(min(1.0, abs(net)))
            qty = int(max(1, round(self.cfg.max_qty * score)))
            out.append(Order(self.agent_id, sym, side, qty, "market", reason="ensemble", score=score))

        return out
