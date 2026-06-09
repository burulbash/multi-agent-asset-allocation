from __future__ import annotations

import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.config import ControllerConfig, MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.common import agent_returns, blend_weight_frames
from mas_stock_agents.ml.controllers.policy_search import search_blend_on_returns


def run_diagnostic_upper_bounds(
    test_results: dict[str, BacktestResult],
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    blend_metadata: MethodMetadata,
    best_metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
) -> dict[str, BacktestResult]:
    returns = agent_returns(test_results)
    agents = [c for c in returns.columns if c != "date"]
    best_agents, best_weights, _ = search_blend_on_returns(returns, agents, controller_cfg, seed)
    blended = blend_weight_frames(test_weights, best_agents, best_weights)
    blend_result = run_backtest(
        test_returns,
        blended,
        metadata=blend_metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=1.0,
    )
    scores = {name: result.metrics.get("sharpe", 0.0) for name, result in test_results.items()}
    winner = max(scores, key=scores.get)
    best_result = run_backtest(
        test_returns,
        test_weights[winner],
        metadata=best_metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=1.0,
    )
    return {blend_metadata.name: blend_result, best_metadata.name: best_result}
