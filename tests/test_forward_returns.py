from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.config import FeatureConfig, SplitConfig
from mas_stock_agents.ml.features import build_features


def test_forward_return_target() -> None:
    dates = pd.date_range("2020-01-01", periods=8, freq="B")
    panel = pd.DataFrame(
        {
            "date": dates,
            "symbol": "AAA",
            "close": [100, 101, 102, 103, 104, 105, 106, 107],
            "ret": [0, 0.01, 0.0099, 0.0098, 0.0097, 0.0096, 0.0095, 0.0094],
            "vol_est": 0.01,
            "tradable": True,
            "asset_class": "equity",
            "kind": "stock",
        }
    )
    table, _, _ = build_features(panel, FeatureConfig(windows=[2], include_symbol_dummies=False), SplitConfig(horizons=[1, 5]))
    first = table.sort_values("date").iloc[0]
    assert np.isclose(first["target_return_5d"], 105 / 100 - 1.0)
    assert pd.Timestamp(first["target_end_date_5d"]) == dates[5]
