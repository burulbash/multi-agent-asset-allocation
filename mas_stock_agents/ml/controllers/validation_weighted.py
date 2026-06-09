from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.config import MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.common import blend_weight_frames, objective, softmax_scores


def run_static_validation_weighted(
    valid_results: dict[str, BacktestResult],
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    cfg: PortfolioConfig,
) -> tuple[BacktestResult, pd.DataFrame]:
    agents = list(valid_results)
    scores = np.asarray([objective(result.metrics) for result in valid_results.values()], dtype=float)
    coeffs = softmax_scores(scores)
    blended = blend_weight_frames(test_weights, agents, coeffs)
    result = run_backtest(
        test_returns,
        blended,
        metadata=metadata,
        cost_bps=cfg.transaction_cost_bps,
        cash_rate=cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=1.0,
    )
    spec = pd.DataFrame({"agent": agents, "blend_weight": coeffs, "validation_objective": scores})
    return result, spec
