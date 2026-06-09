from __future__ import annotations

import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult
from mas_stock_agents.ml.config import MethodMetadata, ResultType
from mas_stock_agents.ml.reporting.tables import results_table, split_leaderboards


def test_clean_leaderboard_excludes_diagnostics() -> None:
    clean_meta = MethodMetadata("clean", ResultType.BASELINE, "fixed", False)
    diag_meta = MethodMetadata("diag", ResultType.DIAGNOSTIC_UPPER_BOUND, "test selection", True)
    nav = pd.DataFrame(
        {"date": ["2020-01-01"], "nav": [1.0], "net_return": [0.0], "turnover": [0.0], "exposure": [1.0], "cash_weight": [0.0]}
    )
    results = {
        "clean": BacktestResult(nav, nav.set_index("date")["net_return"], pd.DataFrame(), {"sharpe": 0.0}, clean_meta),
        "diag": BacktestResult(nav, nav.set_index("date")["net_return"], pd.DataFrame(), {"sharpe": 10.0}, diag_meta),
    }
    clean, diagnostic = split_leaderboards(results_table(results))
    assert "diag" not in set(clean["method"])
    assert "diag" in set(diagnostic["method"])
