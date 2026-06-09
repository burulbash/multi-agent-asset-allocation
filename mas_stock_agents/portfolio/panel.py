from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class PanelData:
    """Dense panel (dates × symbols).

    Arrays are shape (T, N) where:
    - T = number of trading days
    - N = number of symbols

    Columns:
    - close: close price (float)
    - ret: simple return (float)
    - vol: volatility estimate (float)
    """

    dates: pd.DatetimeIndex
    symbols: List[str]
    close: np.ndarray
    ret: np.ndarray
    vol: np.ndarray

    def __post_init__(self) -> None:
        if len(self.symbols) == 0:
            raise ValueError("PanelData.symbols is empty")
        if not isinstance(self.dates, pd.DatetimeIndex):
            self.dates = pd.DatetimeIndex(self.dates)
        t = len(self.dates)
        n = len(self.symbols)
        for name, arr in [("close", self.close), ("ret", self.ret), ("vol", self.vol)]:
            if arr.shape != (t, n):
                raise ValueError(f"{name} must have shape (T,N)=({t},{n}), got {arr.shape}")

    def symbol_index(self, sym: str) -> int:
        return self.symbols.index(sym)

    def select_dates(self, start_date: str | pd.Timestamp, end_date: str | pd.Timestamp) -> "PanelData":
        close, ret, vol, dates = slice_panel(self, start_date, end_date)
        return PanelData(dates=dates, symbols=self.symbols, close=close, ret=ret, vol=vol)


def load_panel_from_csv(csv_path: str, symbols: Optional[List[str]] = None) -> PanelData:
    """Load the project's dataset CSV into a dense panel.

    Expected columns: date, symbol, close, ret, vol_est.
    """

    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {p}")

    df = pd.read_csv(p)
    if "date" not in df.columns or "symbol" not in df.columns:
        raise ValueError("CSV must contain 'date' and 'symbol' columns")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        bad = df[df["date"].isna()].head(5)
        raise ValueError(f"Some 'date' values could not be parsed. Example rows:\n{bad}")

    if symbols is not None:
        df = df[df["symbol"].isin(symbols)].copy()

    # Ensure deterministic symbol ordering.
    symbols_sorted = sorted(df["symbol"].unique().tolist())
    dates_sorted = pd.DatetimeIndex(sorted(df["date"].unique()))

    # Pivot to dense arrays.
    close_df = df.pivot(index="date", columns="symbol", values="close").reindex(index=dates_sorted, columns=symbols_sorted)
    ret_df = df.pivot(index="date", columns="symbol", values="ret").reindex(index=dates_sorted, columns=symbols_sorted)
    vol_col = "vol_est" if "vol_est" in df.columns else "vol"
    vol_df = df.pivot(index="date", columns="symbol", values=vol_col).reindex(index=dates_sorted, columns=symbols_sorted)

    # Validate: full panel, no missing values.
    if close_df.isna().any().any() or ret_df.isna().any().any() or vol_df.isna().any().any():
        # Provide short hint.
        na_counts = {
            "close": int(close_df.isna().sum().sum()),
            "ret": int(ret_df.isna().sum().sum()),
            "vol": int(vol_df.isna().sum().sum()),
        }
        raise ValueError(
            "Dataset is not a full panel (contains NA). "
            f"NA counts: {na_counts}. Run scripts/validate_dataset.py."
        )

    close = close_df.to_numpy(dtype=float)
    ret = ret_df.to_numpy(dtype=float)
    vol = vol_df.to_numpy(dtype=float)

    # Ensure finite
    for name, arr in [("close", close), ("ret", ret), ("vol", vol)]:
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in {name}")

    return PanelData(dates=dates_sorted, symbols=symbols_sorted, close=close, ret=ret, vol=vol)


def slice_panel(panel: PanelData, start_date: str | pd.Timestamp, end_date: str | pd.Timestamp) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Slice a panel by inclusive date range."""

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    if start > end:
        raise ValueError(f"start_date {start} is after end_date {end}")

    mask = (panel.dates >= start) & (panel.dates <= end)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        raise ValueError(f"No dates in range {start.date()}..{end.date()}")

    lo, hi = int(idx.min()), int(idx.max()) + 1
    return panel.close[lo:hi], panel.ret[lo:hi], panel.vol[lo:hi], panel.dates[lo:hi]
