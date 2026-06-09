from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.config import MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.common import blend_weight_frames, objective


def detect_simple_regime(feature_frame: pd.DataFrame) -> pd.DataFrame:
    by_date = feature_frame.groupby("date", sort=True).agg(mom=("asset_ret_20", "mean"), vol=("asset_vol_20", "mean"))
    vol_cut = by_date["vol"].expanding().median().shift(1).fillna(by_date["vol"].median())
    regime = np.where(by_date["mom"] >= 0, "trend_up", "trend_down")
    regime = np.where(by_date["vol"] > vol_cut, regime + "_high_vol", regime + "_low_vol")
    return pd.DataFrame({"date": by_date.index, "regime": regime})


def run_regime_specialized_validated(
    valid_results: dict[str, BacktestResult],
    valid_regimes: pd.DataFrame,
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    test_regimes: pd.DataFrame,
    metadata: MethodMetadata,
    cfg: PortfolioConfig,
) -> tuple[BacktestResult, pd.DataFrame]:
    agents = list(valid_results)
    valid_returns = pd.DataFrame({"date": pd.to_datetime(next(iter(valid_results.values())).nav["date"])})
    for name, result in valid_results.items():
        valid_returns[name] = result.nav["net_return"].to_numpy(dtype=float)
    valid_returns = valid_returns.merge(valid_regimes, on="date", how="left")
    selections: list[dict[str, object]] = []
    weights_by_regime: dict[str, tuple[list[str], np.ndarray]] = {}
    for regime, group in valid_returns.groupby("regime"):
        scores = {agent: objective({"sharpe": group[agent].mean() / (group[agent].std() + 1e-12) * np.sqrt(252.0)}) for agent in agents}
        top = sorted(scores, key=scores.get, reverse=True)[: min(3, len(agents))]
        coeffs = np.ones(len(top), dtype=float) / len(top)
        weights_by_regime[str(regime)] = (top, coeffs)
        selections.append({"regime": regime, "agents": "|".join(top), "weights": "|".join(f"{x:.6f}" for x in coeffs)})
    test_dates = pd.to_datetime(test_returns["date"])
    rows: list[pd.DataFrame] = []
    for date in test_dates:
        regime_row = test_regimes.loc[pd.to_datetime(test_regimes["date"]) == date, "regime"]
        regime = str(regime_row.iloc[0]) if not regime_row.empty else next(iter(weights_by_regime))
        fallback = next(iter(weights_by_regime.values()))
        selected = weights_by_regime[regime] if regime in weights_by_regime else fallback
        top = selected[0]
        coeffs = selected[1]
        rows.append(blend_weight_frames(test_weights, top, coeffs, dates=[date]))
    blended = pd.concat(rows, ignore_index=True)
    result = run_backtest(test_returns, blended, metadata, cfg.transaction_cost_bps, cfg.cash_rate, True, 1.0)
    return result, pd.DataFrame(selections)
