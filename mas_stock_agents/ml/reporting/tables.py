from __future__ import annotations

import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult
from mas_stock_agents.ml.config import ResultType


def results_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for name, result in results.items():
        row: dict[str, object] = {
            "method": name,
            "result_type": result.metadata.result_type.value,
            "selection_protocol": result.metadata.selection_protocol,
            "uses_test_for_selection": result.metadata.uses_test_for_selection,
        }
        row.update(result.metrics)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["uses_test_for_selection", "sharpe"], ascending=[True, False])


def split_leaderboards(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    diagnostic = table["result_type"].isin([ResultType.DIAGNOSTIC_UPPER_BOUND.value, ResultType.ORACLE.value]) | table[
        "uses_test_for_selection"
    ].astype(bool)
    return table.loc[~diagnostic].copy(), table.loc[diagnostic].copy()
