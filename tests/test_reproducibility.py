from __future__ import annotations

import pandas as pd

from mas_stock_agents.data.synthetic import make_synthetic_market_panel


def test_synthetic_generation_reproducible(tmp_path) -> None:
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    make_synthetic_market_panel(a, n_days=40, seed=123)
    make_synthetic_market_panel(b, n_days=40, seed=123)
    pd.testing.assert_frame_equal(pd.read_csv(a), pd.read_csv(b))
