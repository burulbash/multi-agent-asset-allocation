from __future__ import annotations

from typing import Dict

import numpy as np


def _ann_factor(freq: str = "daily") -> float:
    return 252.0


def max_drawdown(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=float)
    if len(eq) == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = eq / np.where(peak == 0, 1.0, peak) - 1.0
    return float(dd.min())


def cagr(equity: np.ndarray, periods_per_year: float = 252.0) -> float:
    eq = np.asarray(equity, dtype=float)
    if len(eq) < 2:
        return 0.0
    years = (len(eq) - 1) / periods_per_year
    if years <= 0 or eq[0] <= 0 or eq[-1] <= 0:
        return 0.0
    return float(eq[-1] ** (1.0 / years) - 1.0)


def annualized_vol(returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    r = np.asarray(returns, dtype=float)
    return float(np.std(r, ddof=1) * np.sqrt(periods_per_year)) if len(r) > 1 else 0.0


def downside_volatility(returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    r = np.asarray(returns, dtype=float)
    downside = r[r < 0]
    if len(downside) == 0:
        return 0.0
    return float(np.std(downside, ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 1 else float(abs(downside[0]) * np.sqrt(periods_per_year))


def sharpe(returns: np.ndarray, periods_per_year: float = 252.0, rf: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return 0.0
    mu = float(np.mean(r) - rf / periods_per_year)
    sig = float(np.std(r, ddof=1))
    return float(mu / sig * np.sqrt(periods_per_year)) if sig > 0 else 0.0


def sortino(returns: np.ndarray, periods_per_year: float = 252.0, rf: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return 0.0
    mu = float(np.mean(r) - rf / periods_per_year)
    downside = r[r < 0]
    dd = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    return float(mu / dd * np.sqrt(periods_per_year)) if dd > 0 else 0.0


def calmar_ratio(equity: np.ndarray, returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    dd = abs(max_drawdown(equity))
    if dd <= 0:
        return 0.0
    return float(cagr(equity, periods_per_year) / dd)


def hit_rate(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    return float((r > 0).mean()) if len(r) > 0 else 0.0


def profit_factor(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    pos = float(r[r > 0].sum())
    neg = float(np.abs(r[r < 0].sum()))
    if neg <= 0:
        return 0.0 if pos <= 0 else float("inf")
    return pos / neg


def value_at_risk(returns: np.ndarray, alpha: float = 0.95) -> float:
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    q = float(np.quantile(r, 1.0 - alpha))
    return max(0.0, -q)


def conditional_value_at_risk(returns: np.ndarray, alpha: float = 0.95) -> float:
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    q = float(np.quantile(r, 1.0 - alpha))
    tail = r[r <= q]
    if len(tail) == 0:
        return max(0.0, -q)
    return max(0.0, -float(np.mean(tail)))


def summarize_metrics(equity: np.ndarray, returns: np.ndarray, turnover: np.ndarray, cost: np.ndarray) -> Dict[str, float]:
    periods = _ann_factor("daily")
    eq = np.asarray(equity, dtype=float)
    r = np.asarray(returns, dtype=float)
    to = np.asarray(turnover, dtype=float)
    c = np.asarray(cost, dtype=float)
    avg_turnover = float(np.mean(to)) if len(to) else 0.0
    avg_cost = float(np.mean(c)) if len(c) else 0.0
    total_cost = float(np.sum(c)) if len(c) else 0.0
    rebalance_count = int(np.sum(to > 1e-12)) if len(to) else 0

    return {
        "total_return": float(eq[-1] - 1.0) if len(eq) else 0.0,
        "cagr": cagr(eq, periods),
        "volatility": annualized_vol(r, periods),
        "downside_volatility": downside_volatility(r, periods),
        "sharpe": sharpe(r, periods),
        "sortino": sortino(r, periods),
        "calmar": calmar_ratio(eq, r, periods),
        "max_drawdown": max_drawdown(eq),
        "var_95": value_at_risk(r, 0.95),
        "cvar_95": conditional_value_at_risk(r, 0.95),
        "var_99": value_at_risk(r, 0.99),
        "cvar_99": conditional_value_at_risk(r, 0.99),
        "turnover": avg_turnover,
        "rebalance_count": rebalance_count,
        "avg_cost": avg_cost,
        "total_cost": total_cost,
        "hit_rate": hit_rate(r),
        "profit_factor": profit_factor(r),
        "median_daily_return": float(np.median(r)) if len(r) else 0.0,
        "best_day": float(np.max(r)) if len(r) else 0.0,
        "worst_day": float(np.min(r)) if len(r) else 0.0,
    }


def compute_metrics(
    *,
    dates: object = None,
    equity: np.ndarray,
    net_ret: np.ndarray,
    turnover: np.ndarray,
    cost: np.ndarray,
) -> Dict[str, float]:
    """Compute standard portfolio metrics.

    The `dates` parameter is accepted for convenience/compatibility but is not
    used in the current metric formulas.
    """
    _ = dates
    return summarize_metrics(equity, net_ret, turnover, cost)
