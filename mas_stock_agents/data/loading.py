from __future__ import annotations

from pathlib import Path

import pandas as pd

from mas_stock_agents.data.synthetic import make_synthetic_market_panel

REQUIRED_COLUMNS = {"date", "symbol", "close", "ret", "vol_est"}


def load_market_panel(path: str | Path, create_if_missing: bool = False) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        if create_if_missing and p.name.startswith("sample_"):
            return make_synthetic_market_panel(p)
        raise FileNotFoundError(f"Market panel not found: {p}")
    df = pd.read_csv(p)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Market panel missing columns: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    if "tradable" not in df.columns:
        df["tradable"] = True
    if "asset_class" not in df.columns:
        df["asset_class"] = "unknown"
    if "kind" not in df.columns:
        df["kind"] = "asset"
    if "role" not in df.columns:
        df["role"] = "tradeable"
    if "dollar_volume" not in df.columns:
        df["dollar_volume"] = 1.0
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)
