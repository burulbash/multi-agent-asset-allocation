from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.config import FeatureConfig, SplitConfig


def build_features(panel: pd.DataFrame, features: FeatureConfig, split: SplitConfig) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = panel.copy()
    df["date"] = pd.to_datetime(df["date"])
    symbols = sorted(df.loc[df["tradable"].astype(bool), "symbol"].unique().tolist())
    close = df.pivot(index="date", columns="symbol", values="close").sort_index()[symbols]
    ret = df.pivot(index="date", columns="symbol", values="ret").sort_index()[symbols]
    pieces: list[pd.Series] = []

    def stack(name: str, frame: pd.DataFrame) -> None:
        ser = frame.stack()
        ser.name = name
        pieces.append(ser)

    def cross_sectional_zscore(frame: pd.DataFrame) -> pd.DataFrame:
        center = frame.mean(axis=1)
        scale = frame.std(axis=1, ddof=0).replace(0.0, np.nan)
        return frame.sub(center, axis=0).div(scale, axis=0).clip(-5.0, 5.0)

    stack("asset_ret_1", ret)
    stack("asset_vol_est", df.pivot(index="date", columns="symbol", values="vol_est").sort_index()[symbols])
    for window in features.windows:
        rolling_ret = ret.rolling(window, min_periods=max(2, min(window, 5))).sum()
        rolling_vol = ret.rolling(window, min_periods=max(2, min(window, 5))).std()
        ma = close.rolling(window, min_periods=max(2, min(window, 5))).mean()
        peak = close.rolling(window, min_periods=max(2, min(window, 5))).max()
        stack(f"asset_ret_{window}", rolling_ret)
        stack(f"asset_vol_{window}", rolling_vol)
        stack(f"asset_ma_gap_{window}", close / ma - 1.0)
        stack(f"asset_drawdown_{window}", close / peak - 1.0)
        stack(f"xs_rank_ret_{window}", rolling_ret.rank(axis=1, pct=True))
        stack(f"xs_rank_low_vol_{window}", (-rolling_vol).rank(axis=1, pct=True))
        stack(f"xs_z_ret_{window}", cross_sectional_zscore(rolling_ret))
        stack(f"xs_z_low_vol_{window}", cross_sectional_zscore(-rolling_vol))

    table = pd.concat(pieces, axis=1).reset_index().rename(columns={"level_0": "date", "level_1": "symbol"})
    horizons = sorted({1, 5, 21, *[int(h) for h in split.horizons]})
    target_parts: list[pd.Series] = []
    for h in horizons:
        fwd = close.shift(-h) / close - 1.0
        end_dates = pd.Series(close.index, index=close.index).shift(-h)
        end_frame = pd.DataFrame(np.repeat(end_dates.to_numpy()[:, None], len(symbols), axis=1), index=close.index, columns=symbols)
        target_parts.append(fwd.stack().rename(f"target_return_{h}d"))
        target_parts.append(end_frame.stack().rename(f"target_end_date_{h}d"))
    target_parts.append((close.shift(-1) / close - 1.0).stack().rename("next_return_1d"))
    targets = pd.concat(target_parts, axis=1)
    table = table.join(targets, on=["date", "symbol"])

    static = df.drop_duplicates("symbol").set_index("symbol")[["asset_class", "kind"]]
    if features.include_symbol_dummies:
        dummies = pd.get_dummies(pd.Series(symbols, index=symbols), prefix="symbol", dtype=float)
        static = static.join(dummies)
    table = table.merge(static.reset_index(), on="symbol", how="left")
    for col in ["asset_class", "kind"]:
        table = pd.concat([table, pd.get_dummies(table[col], prefix=col, dtype=float)], axis=1)
    table = table.replace([np.inf, -np.inf], np.nan).dropna(subset=["target_return_5d", "next_return_1d"]).reset_index(drop=True)
    feature_cols = [
        c
        for c in table.columns
        if c not in {"date", "symbol", "asset_class", "kind", "next_return_1d"}
        and not c.startswith("target_return_")
        and not c.startswith("target_end_date_")
        and pd.api.types.is_numeric_dtype(table[c])
    ]
    return table, feature_cols, symbols
