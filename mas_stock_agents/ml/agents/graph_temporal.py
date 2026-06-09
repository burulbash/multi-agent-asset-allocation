from __future__ import annotations

import numpy as np
import pandas as pd


def identity_graph_scores(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["date", "symbol"]].copy()
    ret_mid = frame["asset_ret_20"] if "asset_ret_20" in frame else frame["asset_ret_5"]
    ret_long = frame["asset_ret_60"] if "asset_ret_60" in frame else ret_mid
    low_vol = frame["xs_rank_low_vol_20"] if "xs_rank_low_vol_20" in frame else frame.get("xs_rank_low_vol_5", 0.5)
    out["score"] = 0.55 * ret_mid + 0.30 * ret_long + 0.15 * low_vol
    return out


def rolling_corr_graph_scores(frame: pd.DataFrame, returns_wide: pd.DataFrame, lookback: int = 60) -> pd.DataFrame:
    wide = returns_wide.copy()
    wide["date"] = pd.to_datetime(wide["date"])
    wide = wide.set_index("date").sort_index()
    rows: list[pd.DataFrame] = []
    base = frame.copy()
    base["date"] = pd.to_datetime(base["date"])
    for date, group in base.groupby("date", sort=True):
        hist = wide.loc[wide.index < pd.Timestamp(date)].tail(lookback)
        if len(hist) < max(5, lookback // 4):
            corr_strength = pd.Series(0.0, index=group["symbol"].to_numpy())
        else:
            corr = hist.corr().fillna(0.0).clip(lower=0.0)
            corr_arr = corr.to_numpy(copy=True)
            np.fill_diagonal(corr_arr, 0.0)
            corr = pd.DataFrame(corr_arr, index=corr.index, columns=corr.columns)
            corr_strength = corr.mean(axis=1)
        local = group[["date", "symbol"]].copy()
        ret_mid = group["asset_ret_20"] if "asset_ret_20" in group else group["asset_ret_5"]
        ret_long = group["asset_ret_60"] if "asset_ret_60" in group else ret_mid
        low_vol = group["xs_rank_low_vol_20"] if "xs_rank_low_vol_20" in group else group.get("xs_rank_low_vol_5", 0.5)
        local["score"] = (
            0.45 * ret_mid.to_numpy(dtype=float)
            + 0.25 * ret_long.to_numpy(dtype=float)
            + 0.20 * low_vol.to_numpy(dtype=float)
            + 0.10 * group["symbol"].map(corr_strength).fillna(0.0).to_numpy(dtype=float)
        )
        rows.append(local)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["date", "symbol", "score"])
