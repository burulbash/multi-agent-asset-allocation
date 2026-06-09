from __future__ import annotations

import pandas as pd


def top_methods(table: pd.DataFrame, n: int = 8) -> list[str]:
    if table.empty:
        return []
    return table.sort_values("sharpe", ascending=False).head(n)["method"].tolist()
