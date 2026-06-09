from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import run_backtest
from mas_stock_agents.ml.config import MethodMetadata, ResultType


def _metadata() -> MethodMetadata:
    return MethodMetadata("test", ResultType.BASELINE, "test", False)


def test_nav_update_and_cash_weight() -> None:
    returns = pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "AAA": [0.10, 0.00], "BBB": [0.00, 0.10]})
    weights = pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "AAA": [0.25, 0.25], "BBB": [0.25, 0.25]})
    result = run_backtest(returns, weights, _metadata(), cost_bps=0.0, normalize_to_full_exposure=False)
    assert np.isclose(result.nav.loc[0, "cash_weight"], 0.5)
    assert np.isclose(result.nav.loc[0, "nav"], 1.025)
    assert (result.nav["turnover"] >= 0).all()


def test_fully_invested_has_no_hidden_cash() -> None:
    returns = pd.DataFrame({"date": ["2020-01-01"], "AAA": [0.01], "BBB": [0.02], "CCC": [0.03], "DDD": [0.04]})
    weights = pd.DataFrame({"date": ["2020-01-01"], "AAA": [1.0], "BBB": [0.0], "CCC": [0.0], "DDD": [0.0]})
    result = run_backtest(returns, weights, _metadata(), cost_bps=0.0, normalize_to_full_exposure=True, max_weight=0.5)
    assert np.isclose(result.nav.loc[0, "exposure"], 1.0)
    assert np.isclose(result.nav.loc[0, "cash_weight"], 0.0)
