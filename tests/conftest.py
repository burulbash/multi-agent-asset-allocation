from __future__ import annotations

import pandas as pd
import pytest

from mas_stock_agents.data.synthetic import make_synthetic_market_panel
from mas_stock_agents.ml.config import FeatureConfig, SplitConfig
from mas_stock_agents.ml.features import build_features


@pytest.fixture
def sample_feature_frame(tmp_path):
    path = tmp_path / "sample.csv"
    make_synthetic_market_panel(path, n_days=90, seed=12, symbols=("AAA", "BBB", "CCC", "DDD"))
    panel = pd.read_csv(path)
    frame, feature_cols, symbols = build_features(
        panel, FeatureConfig(windows=[5, 20], include_symbol_dummies=False), SplitConfig(horizons=[1, 5])
    )
    return frame, feature_cols, symbols
