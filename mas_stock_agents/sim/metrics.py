from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Perf:
    total_return: float
    sharpe: float
    max_drawdown: float
    var_95: float
    cvar_95: float


def max_drawdown(nav: np.ndarray) -> float:
    if len(nav) < 2:
        return 0.0
    peak = np.maximum.accumulate(nav)
    dd = 1.0 - nav / (peak + 1e-12)
    return float(dd.max())


def var_cvar(returns: np.ndarray, level: float = 0.95):
    if len(returns) < 10:
        return 0.0, 0.0
    q = float(np.quantile(returns, 1.0 - level))
    tail = returns[returns <= q]
    cvar = float(tail.mean()) if len(tail) else q
    return q, cvar


def sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    return float(returns.mean() / (returns.std() + 1e-12))


def compute(nav: np.ndarray) -> Perf:
    if len(nav) < 2:
        return Perf(0.0, 0.0, 0.0, 0.0, 0.0)
    rets = nav[1:] / nav[:-1] - 1.0
    tr = float(nav[-1] / nav[0] - 1.0)
    sr = sharpe(rets)
    mdd = max_drawdown(nav)
    v, c = var_cvar(rets, 0.95)
    return Perf(tr, sr, mdd, v, c)
