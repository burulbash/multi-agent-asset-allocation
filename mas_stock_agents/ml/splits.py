from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from mas_stock_agents.ml.config import SplitConfig


@dataclass(frozen=True)
class TimeSplits:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def split_by_time(table: pd.DataFrame, cfg: SplitConfig) -> TimeSplits:
    date = pd.to_datetime(table["date"])
    train = _slice(table, date, cfg.train_start, cfg.train_end, cfg, embargo=True)
    valid = _slice(table, date, cfg.valid_start, cfg.valid_end, cfg, embargo=True)
    test = _slice(table, date, cfg.test_start, cfg.test_end, cfg, embargo=False)
    if train.empty or valid.empty or test.empty:
        raise ValueError(f"Empty time split: train={len(train)} valid={len(valid)} test={len(test)}")
    return TimeSplits(train=train, valid=valid, test=test)


def _slice(table: pd.DataFrame, date: pd.Series, start: str, end: str, cfg: SplitConfig, embargo: bool) -> pd.DataFrame:
    end_ts = pd.Timestamp(end)
    mask = (date >= pd.Timestamp(start)) & (date <= end_ts)
    if cfg.purge_embargo:
        for h in cfg.horizons:
            col = f"target_end_date_{int(h)}d"
            if col in table.columns:
                mask &= pd.to_datetime(table[col]).le(end_ts)
        if embargo and cfg.embargo_days > 0:
            mask &= date <= end_ts - pd.Timedelta(days=int(cfg.embargo_days))
    return table.loc[mask].copy().sort_values(["date", "symbol"]).reset_index(drop=True)


def validate_ordered_splits(cfg: SplitConfig) -> None:
    if not (pd.Timestamp(cfg.train_end) < pd.Timestamp(cfg.valid_start) <= pd.Timestamp(cfg.valid_end) < pd.Timestamp(cfg.test_start)):
        raise ValueError("Expected ordered train < valid < test date ranges")
