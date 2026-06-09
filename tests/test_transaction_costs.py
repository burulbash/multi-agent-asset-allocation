from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import run_backtest
from mas_stock_agents.ml.config import MethodMetadata, ResultType


def test_transaction_cost_formula() -> None:
    meta = MethodMetadata("cost", ResultType.BASELINE, "test", False)
    returns = pd.DataFrame({"date": ["2020-01-01"], "AAA": [0.01], "BBB": [0.0]})
    weights = pd.DataFrame({"date": ["2020-01-01"], "AAA": [1.0], "BBB": [0.0]})
    result = run_backtest(returns, weights, meta, cost_bps=10.0, normalize_to_full_exposure=True, max_weight=1.0)
    assert np.isclose(result.nav.loc[0, "net_return"], 0.01 - 1.0 * 10.0 / 10000.0)


def test_zero_turnover_zero_cost_after_first_day() -> None:
    meta = MethodMetadata("cost", ResultType.BASELINE, "test", False)
    returns = pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "AAA": [0.0, 0.0], "BBB": [0.0, 0.0]})
    weights = pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "AAA": [0.5, 0.5], "BBB": [0.5, 0.5]})
    result = run_backtest(returns, weights, meta, cost_bps=10.0, normalize_to_full_exposure=True, max_weight=1.0)
    assert np.isclose(result.nav.loc[1, "cost"], 0.0)
