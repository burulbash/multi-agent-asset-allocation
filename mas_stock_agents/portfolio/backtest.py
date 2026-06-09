from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .panel import PanelData
from .strategies import Strategy, StrategyContext


@dataclass
class BacktestResult:
    dates: pd.DatetimeIndex
    equity: np.ndarray
    net_ret: np.ndarray
    turnover: np.ndarray
    cost: np.ndarray
    weights: np.ndarray  # (T, N+1)


def _rebalance_mask(dates: pd.DatetimeIndex, mode: str) -> np.ndarray:
    mode = (mode or "weekly").lower()
    if mode == "daily":
        return np.ones(len(dates), dtype=bool)
    if mode != "weekly":
        raise ValueError(f"Unknown rebalance mode: {mode}")

    # Weekly rebalance on first available trading day of each ISO week.
    iso_week = dates.isocalendar().week.to_numpy()
    iso_year = dates.isocalendar().year.to_numpy()
    key = iso_year.astype(int) * 100 + iso_week.astype(int)
    mask = np.zeros(len(dates), dtype=bool)
    prev = None
    for i, k in enumerate(key):
        if prev is None or k != prev:
            mask[i] = True
            prev = k
    return mask


def run_backtest(
    panel: PanelData,
    strategy: Strategy,
    start_date: str,
    end_date: str,
    lookback: int = 60,
    rebalance: str = "weekly",
    cost_bps: float = 10.0,
    ctx: Optional[StrategyContext] = None,
    seed: Optional[int] = None,
    save_weights: bool = True,
) -> BacktestResult:
    """Run a single backtest.

    Decisions are made *at the start* of day t using history up to t-1.
    Portfolio return is then realized on day t.

    Transaction cost model:
    - cost = cost_bps / 10000 * turnover
    - turnover = sum(|w_new - w_old|) including cash weight
    """

    if ctx is None:
        ctx = StrategyContext(bond_symbols=[])

    dates = panel.dates
    start_dt = pd.Timestamp(start_date)
    end_dt = pd.Timestamp(end_date)

    # indices inclusive
    if start_dt < dates[0] or end_dt > dates[-1]:
        raise ValueError(f"Backtest range {start_dt}..{end_dt} outside dataset {dates[0]}..{dates[-1]}")

    start_idx = int(np.searchsorted(dates.values, start_dt.to_datetime64(), side="left"))
    end_idx = int(np.searchsorted(dates.values, end_dt.to_datetime64(), side="right")) - 1

    if start_idx <= lookback:
        raise ValueError(
            f"start_date {start_dt.date()} is too early for lookback={lookback}. "
            f"Need at least {lookback+1} days of history before start." 
        )

    # Work on a slice of the panel [start_idx..end_idx]
    sl_dates = dates[start_idx : end_idx + 1]

    # Determine rebalancing days in the slice
    rebal_mask = _rebalance_mask(sl_dates, rebalance)

    n_assets = len(panel.symbols)
    # weights include cash at the end
    w = np.zeros(n_assets + 1, dtype=float)
    w[:-1] = 1.0 / n_assets
    w[-1] = 0.0

    strategy.reset(panel, ctx, seed=seed)

    T = len(sl_dates)
    equity = np.ones(T, dtype=float)
    net_ret = np.zeros(T, dtype=float)
    turnover = np.zeros(T, dtype=float)
    cost = np.zeros(T, dtype=float)
    weights = np.zeros((T, n_assets + 1), dtype=float)

    # We start at t=0 in sliced coordinates = global start_idx.
    # Decision for t uses history up to t-1 in global coordinates.
    for t in range(T):
        g = start_idx + t
        # Strategy sees the same global index.
        if rebal_mask[t]:
            w_new = strategy.propose(g, panel, lookback=lookback, w_prev=w, ctx=ctx)
            w_new = np.asarray(w_new, dtype=float)
            if w_new.shape != w.shape:
                raise ValueError(f"Strategy {strategy.name} returned wrong shape {w_new.shape}, expected {w.shape}")
            turnover[t] = float(np.abs(w_new - w).sum())
            cost[t] = float(cost_bps) / 10000.0 * turnover[t]
            w = w_new

        # Realize daily return on day g
        r_assets = panel.ret[g]  # shape (N,)
        # cash return = 0
        r = float(np.dot(w[:-1], r_assets)) - cost[t]
        net_ret[t] = r
        if t == 0:
            equity[t] = 1.0 * (1.0 + r)
        else:
            equity[t] = equity[t - 1] * (1.0 + r)

        weights[t] = w

        # update strategy internal state
        strategy.on_day_end(g, panel, w_current=w, daily_ret_assets=r_assets)

    if not save_weights:
        weights = weights[:1]

    return BacktestResult(
        dates=sl_dates,
        equity=equity,
        net_ret=net_ret,
        turnover=turnover,
        cost=cost,
        weights=weights,
    )
