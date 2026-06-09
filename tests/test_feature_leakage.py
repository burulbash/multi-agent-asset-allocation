from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.agents.multi_horizon import blend_horizon_score_columns
from mas_stock_agents.ml.config import FeatureConfig, SplitConfig
from mas_stock_agents.ml.features import build_features


def test_rolling_features_use_current_and_past_only() -> None:
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    ret = [0.0, 0.01, 0.02, -0.01, 0.03, -0.02, 0.01, 0.0, 0.02, -0.01]
    panel = pd.DataFrame(
        {
            "date": dates,
            "symbol": "AAA",
            "close": np.cumprod([100, *[1 + r for r in ret[1:]]]),
            "ret": ret,
            "vol_est": 0.01,
            "tradable": True,
            "asset_class": "equity",
            "kind": "stock",
        }
    )
    table, _, _ = build_features(panel, FeatureConfig(windows=[3], include_symbol_dummies=False), SplitConfig(horizons=[1]))
    row = table.loc[table["date"] == dates[3]].iloc[0]
    assert np.isclose(row["asset_ret_3"], sum(ret[1:4]))


def test_multi_horizon_blend_does_not_use_target_columns() -> None:
    scores = pd.DataFrame(
        {
            "date": ["2020-01-01"],
            "symbol": ["AAA"],
            "score_1d": [1.0],
            "score_5d": [2.0],
            "score_21d": [3.0],
            "target_return_21d": [999.0],
        }
    )
    out = blend_horizon_score_columns(scores)
    assert out.loc[0, "score"] < 999.0
