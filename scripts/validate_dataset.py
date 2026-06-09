"""Validate a built dataset CSV against project data-quality checks.

Checks:
- required columns exist
- time is either finite numeric or parseable date-like
- no duplicates by (time, symbol)
- (date, symbol) uniqueness
- for each date, all symbols are present (or report missing)
- NaN counts per column

Usage:
  python scripts/validate_dataset.py --csv data/market_real.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["time", "date", "symbol", "kind", "close", "ret", "vol_est"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to dataset CSV")
    ap.add_argument("--show", type=int, default=10, help="How many bad rows to print")
    args = ap.parse_args()

    p = Path(args.csv)
    if not p.exists():
        raise SystemExit(f"Not found: {p}")

    df = pd.read_csv(p)
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Missing required columns: {missing_cols}")

    # Basic sanity
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_date = df["date"].isna()
    if bad_date.any():
        print("Bad 'date' rows:")
        print(df.loc[bad_date].head(args.show))
        raise SystemExit("Column 'date' has non-parsable values")

    # time numeric/date-like + finite
    time_num = pd.to_numeric(df["time"], errors="coerce")
    if time_num.isna().any():
        time_dt = pd.to_datetime(df["time"], errors="coerce")
        bad_time = time_dt.isna()
        time_key = time_dt
    else:
        bad_time = time_num.isna() | ~np.isfinite(time_num.to_numpy())
        time_key = time_num
    if bad_time.any():
        print("Bad rows in 'time' (showing up to 10):")
        print(df.loc[bad_time].head(args.show))
        raise SystemExit("Column 'time' contains NaN/inf/non-parseable values")
    df["_time_key"] = time_key

    # duplicates
    dup_time_symbol = df.duplicated(["_time_key", "symbol"], keep=False)
    if dup_time_symbol.any():
        print("Duplicates by (time, symbol):")
        print(df.loc[dup_time_symbol].sort_values(["time", "symbol"]).head(args.show))
        raise SystemExit("Found duplicates by (time, symbol)")

    dup_date_symbol = df.duplicated(["date", "symbol"], keep=False)
    if dup_date_symbol.any():
        print("Duplicates by (date, symbol):")
        print(df.loc[dup_date_symbol].sort_values(["date", "symbol"]).head(args.show))
        raise SystemExit("Found duplicates by (date, symbol)")

    # completeness per date
    symbols = sorted(df["symbol"].dropna().unique().tolist())
    expected = len(symbols)
    counts = df.groupby("date")["symbol"].nunique()
    incomplete_dates = counts[counts != expected]
    if not incomplete_dates.empty:
        print(f"Incomplete dates: {len(incomplete_dates)} (expected {expected} symbols each)")
        print(incomplete_dates.head(args.show))
    else:
        print("OK: all dates have all symbols")

    # NA counts
    na = df.isna().sum().sort_values(ascending=False)
    print("\nNA counts:")
    print(na[na > 0].to_string())

    # Summary
    n_steps = df["_time_key"].nunique()
    n_sym = df["symbol"].nunique()
    d0, d1 = df["date"].min().date(), df["date"].max().date()
    print("\nSummary:")
    print(f"  steps (unique time): {n_steps}")
    print(f"  symbols: {n_sym}")
    print(f"  date range: {d0} .. {d1}")
    print(f"  rows: {len(df)}")


if __name__ == "__main__":
    main()
