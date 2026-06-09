from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = {"time", "date", "symbol", "kind", "close", "ret", "vol_est"}


def load_market_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "time" not in df.columns:
        df = pd.read_csv(path, header=[0, 1])

    df.columns = [str(c[0]) if isinstance(c, tuple) else str(c) for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    df = df.dropna(axis=1, how="all")

    miss = REQUIRED - set(df.columns)
    if miss:
        raise ValueError(f"Dataset missing columns: {sorted(miss)}")

    df = df.replace([np.inf, -np.inf], np.nan)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    time_numeric = pd.to_numeric(df["time"], errors="coerce")
    if time_numeric.notna().all():
        df["time"] = time_numeric.astype(int)
    else:
        time_as_date = pd.to_datetime(df["time"], errors="coerce")
        fallback_date = df["date"].where(df["date"].notna(), time_as_date)
        if fallback_date.isna().any():
            bad = df.loc[fallback_date.isna(), ["time", "date"]].head(5).to_dict("records")
            raise ValueError(f"Column 'time' must be numeric or parseable as dates; examples: {bad}")
        ordered = pd.Index(sorted(pd.to_datetime(fallback_date.dropna().unique())))
        mapping = {date: idx for idx, date in enumerate(ordered)}
        df["date"] = pd.to_datetime(fallback_date)
        df["time"] = df["date"].map(mapping).astype(int)
    df = df.dropna(subset=["time", "date", "symbol", "close"]).copy()
    return df.sort_values(["time", "symbol"]).reset_index(drop=True)
