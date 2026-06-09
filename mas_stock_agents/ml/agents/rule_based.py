from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import cap_weights
from mas_stock_agents.ml.config import PortfolioConfig


def _dates_symbols(features: pd.DataFrame, symbols: list[str]) -> tuple[pd.DatetimeIndex, list[str]]:
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(features["date"]).unique()))
    return dates, symbols


def _empty(dates: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=dates, columns=symbols).rename_axis("date").reset_index()


def _assign_topk(
    frame: pd.DataFrame, score_col: str, symbols: list[str], cfg: PortfolioConfig, scale_col: str | None = None
) -> pd.DataFrame:
    dates, _ = _dates_symbols(frame, symbols)
    out = _empty(dates, symbols).set_index("date")
    for date, group in frame.groupby("date", sort=True):
        group = group.copy()
        group[score_col] = group[score_col].fillna(-1e9)
        ranked = group.sort_values(score_col, ascending=False).head(cfg.top_k)
        raw = np.zeros(len(symbols), dtype=float)
        if not ranked.empty:
            values = ranked[score_col].to_numpy(dtype=float)
            values = values - float(np.nanmax(values))
            weights = np.exp(values / max(cfg.allocation_temperature, 1e-6))
            weights = weights / max(float(weights.sum()), 1e-12)
            if scale_col is not None:
                scale = float(np.clip(ranked[scale_col].mean(), 0.0, 1.0))
                weights *= scale
            for symbol, weight in zip(ranked["symbol"], weights, strict=False):
                raw[symbols.index(symbol)] = float(weight)
        normalize = scale_col is None and cfg.normalize_to_full_exposure
        out.loc[pd.Timestamp(date), symbols] = cap_weights(raw, cfg.max_weight, normalize)
    return out.reset_index()


def build_rule_based_weights(features: pd.DataFrame, symbols: list[str], cfg: PortfolioConfig) -> dict[str, pd.DataFrame]:
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    dates, _ = _dates_symbols(df, symbols)

    equal = _empty(dates, symbols).set_index("date")
    eq_raw = np.ones(len(symbols), dtype=float) / len(symbols)
    eq = cap_weights(eq_raw, cfg.max_weight, True)
    for col, weight in zip(symbols, eq, strict=False):
        equal[col] = weight

    proxy = _empty(dates, symbols).set_index("date")
    proxy_symbol = "SPY" if "SPY" in symbols else symbols[0]
    proxy[proxy_symbol] = 1.0
    proxy.loc[:, symbols] = cap_weights(proxy[symbols].iloc[0].to_numpy(), max(cfg.max_weight, 1.0), True)

    momentum = _assign_topk(df, "asset_ret_20", symbols, cfg)
    low_vol = _assign_topk(df, "xs_rank_low_vol_20", symbols, cfg)

    defensive_df = df.copy()
    vol_rank = defensive_df.get("xs_rank_low_vol_20", pd.Series(0.5, index=defensive_df.index))
    drawdown = defensive_df.get("asset_drawdown_60", pd.Series(0.0, index=defensive_df.index))
    defensive_df["defensive_score"] = 0.65 * vol_rank - 0.35 * drawdown.abs()
    defensive_df["risk_scale"] = np.clip(1.0 + defensive_df["asset_ret_20"], 0.35, 1.0)
    defensive = _assign_topk(defensive_df, "defensive_score", symbols, cfg, scale_col="risk_scale")

    recovery_df = df.copy()
    recovery_drawdown = recovery_df.get("asset_drawdown_60", recovery_df.get("asset_drawdown_20", pd.Series(0.0, index=recovery_df.index)))
    recovery_return = recovery_df.get("asset_ret_20", recovery_df.get("asset_ret_5", pd.Series(0.0, index=recovery_df.index)))
    recovery_df["recovery_score"] = -recovery_drawdown.abs() + 0.50 * recovery_return
    recovery = _assign_topk(recovery_df, "recovery_score", symbols, cfg)

    return {
        "equal_weight": equal.reset_index(),
        "buy_and_hold_market_proxy": proxy.reset_index(),
        "momentum": momentum,
        "low_volatility": low_vol,
        "defensive_rule": defensive,
        "drawdown_recovery": recovery,
    }
