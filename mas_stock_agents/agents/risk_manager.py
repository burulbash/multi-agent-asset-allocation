from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from mas_stock_agents.agents.base import Agent
from mas_stock_agents.market.types import Order


@dataclass
class RiskManagerConfig:
    max_drawdown: float
    var_level: float
    cvar_level: float
    var_window: int
    hard_stop_on_dd: bool
    risk_scale_min: float
    risk_scale_max: float


class RiskManager(Agent):
    """Риск-фильтр: DD + rolling VaR/CVaR; масштабирует объём сделок."""

    def __init__(self, agent_id: str, cfg: RiskManagerConfig):
        super().__init__(agent_id)
        self.cfg = cfg

    def _var_cvar(self, rets: np.ndarray, level: float):
        if len(rets) < 10:
            return 0.0, 0.0
        q = float(np.quantile(rets, 1.0 - level))
        tail = rets[rets <= q]
        cvar = float(tail.mean()) if len(tail) else q
        return q, cvar

    def on_step(self, t, obs, portfolio, history) -> List[Order]:
        intents: List[Order] = history.get("ensemble_orders", [])
        if not intents:
            return []

        nav = np.array(history.get("nav_series", []), dtype=float)
        if len(nav) >= 5:
            peak = float(np.max(nav))
            dd = float(1.0 - nav[-1] / (peak + 1e-12))
        else:
            dd = 0.0

        rets = np.array(history.get("portfolio_returns", []), dtype=float)
        window = rets[-self.cfg.var_window:] if len(rets) >= self.cfg.var_window else rets
        var, cvar = self._var_cvar(window, self.cfg.var_level)

        risk_scale = 1.0
        if dd > self.cfg.max_drawdown:
            risk_scale = 0.0 if self.cfg.hard_stop_on_dd else 0.3
        if var < -0.02:
            risk_scale *= 0.6
        if cvar < -0.03:
            risk_scale *= 0.6

        risk_scale = float(np.clip(risk_scale, self.cfg.risk_scale_min, self.cfg.risk_scale_max))

        out: List[Order] = []
        for o in intents:
            q = int(max(0, round(o.qty * risk_scale)))
            if q <= 0:
                continue
            out.append(Order(**{**o.__dict__, "qty": q, "reason": "risk_filtered"}))

        return out
