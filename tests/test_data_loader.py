from __future__ import annotations

import pandas as pd

from mas_stock_agents.data.dataset import load_market_data
from mas_stock_agents.data.synthetic import make_synthetic_market_panel


def test_load_market_data_accepts_date_like_time(tmp_path) -> None:
    path = tmp_path / "sample_market_panel.csv"
    make_synthetic_market_panel(path, n_days=20, seed=1, symbols=("SPY", "QQQ"))
    loaded = load_market_data(str(path))
    assert not loaded.empty
    assert pd.api.types.is_integer_dtype(loaded["time"])
    assert loaded["time"].min() == 0
    assert loaded.groupby("time")["date"].nunique().eq(1).all()
