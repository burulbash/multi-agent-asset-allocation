from __future__ import annotations

import pandas as pd

from mas_stock_agents.ml.config import SplitConfig
from mas_stock_agents.ml.splits import split_by_time, validate_ordered_splits


def test_ordered_splits_and_purge() -> None:
    cfg = SplitConfig(
        train_start="2020-01-01",
        train_end="2020-01-10",
        valid_start="2020-01-11",
        valid_end="2020-01-20",
        test_start="2020-01-21",
        test_end="2020-01-31",
        horizons=[5],
        embargo_days=0,
    )
    validate_ordered_splits(cfg)
    table = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", "2020-01-31", freq="D"),
            "symbol": "AAA",
            "target_end_date_5d": pd.date_range("2020-01-06", "2020-02-05", freq="D"),
        }
    )
    splits = split_by_time(table, cfg)
    assert pd.to_datetime(splits.train["target_end_date_5d"]).max() <= pd.Timestamp(cfg.train_end)
    assert pd.to_datetime(splits.valid["target_end_date_5d"]).max() <= pd.Timestamp(cfg.valid_end)
    assert pd.to_datetime(splits.train["date"]).max() < pd.to_datetime(splits.valid["date"]).min()
