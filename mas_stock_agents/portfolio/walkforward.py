from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional

import pandas as pd


@dataclass
class WalkForwardSplit:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_walkforward_splits(
    dates: pd.DatetimeIndex,
    train_years: int = 5,
    test_years: int = 1,
    step_years: int = 1,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> List[WalkForwardSplit]:
    """Generate calendar-based walk-forward splits.

    We use date offsets (years) and then snap to the nearest available trading
    date within the panel.
    """

    if len(dates) == 0:
        return []

    idx = pd.DatetimeIndex(dates)
    min_d, max_d = idx.min(), idx.max()

    if start_date is not None:
        min_d = max(min_d, pd.Timestamp(start_date))
    if end_date is not None:
        max_d = min(max_d, pd.Timestamp(end_date))

    # Ensure bounds are in the index
    min_d = idx[idx.get_indexer([min_d], method="bfill")[0]]
    max_d = idx[idx.get_indexer([max_d], method="ffill")[0]]

    splits: List[WalkForwardSplit] = []

    cursor = min_d
    while True:
        train_start = cursor
        train_end = train_start + pd.DateOffset(years=train_years)
        test_end = train_end + pd.DateOffset(years=test_years)

        if test_end > max_d:
            break

        # Snap to nearest available dates
        train_end_snap = idx[idx.get_indexer([train_end], method="ffill")[0]]
        test_start_snap = idx[idx.get_indexer([train_end_snap], method="bfill")[0]]
        test_end_snap = idx[idx.get_indexer([test_end], method="ffill")[0]]

        splits.append(
            WalkForwardSplit(
                train_start=train_start,
                train_end=train_end_snap,
                test_start=test_start_snap,
                test_end=test_end_snap,
            )
        )

        cursor = cursor + pd.DateOffset(years=step_years)
        cursor = idx[idx.get_indexer([cursor], method="bfill")[0]]
        if cursor >= max_d:
            break

    return splits
