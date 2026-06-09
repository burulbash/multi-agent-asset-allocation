from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mas_stock_agents.ml.config import TrainingConfig


def build_specialized_scores(
    train: pd.DataFrame,
    apply_frame: pd.DataFrame,
    feature_cols: list[str],
    cfg: TrainingConfig,
    enabled_methods: list[str],
) -> dict[str, pd.DataFrame]:
    enabled = set(enabled_methods)
    base = apply_frame[["date", "symbol"]].copy()
    out: dict[str, pd.DataFrame] = {}

    targets = _specialized_targets(train)
    model_specs = {
        "residual_alpha_rank_21d": targets.get("residual_alpha_21d"),
        "volatility_adjusted_rank_21d": targets.get("volatility_adjusted_21d"),
        "downside_safe_rank_21d": targets.get("downside_safe_21d"),
    }
    for name, target in model_specs.items():
        if name not in enabled or target is None:
            continue
        out[name] = _fit_predict_score(train, apply_frame, feature_cols, target, base, cfg)

    if "mean_reversion_5d" in enabled:
        out["mean_reversion_5d"] = _mean_reversion_score(apply_frame)
    if "trend_rank_63d" in enabled:
        out["trend_rank_63d"] = _trend_score(apply_frame)
    if "sharpe_rank_21d" in enabled:
        out["sharpe_rank_21d"] = _sharpe_score(apply_frame)
    return out


def _specialized_targets(train: pd.DataFrame) -> dict[str, pd.Series]:
    local = train.copy()
    market = _market_forward_return(local, horizon=21)
    asset_vol = local.get("asset_vol_20", local.get("asset_vol_5", pd.Series(0.01, index=local.index))).abs().replace(0.0, np.nan)
    target_21d = local["target_return_21d"].astype(float)
    target_5d = local["target_return_5d"].astype(float)
    downside = target_21d.clip(upper=0.0).abs()
    return {
        "residual_alpha_21d": target_21d - market,
        "volatility_adjusted_21d": target_21d / asset_vol.fillna(asset_vol.median()).clip(lower=1e-4),
        "downside_safe_21d": target_21d - 0.50 * downside,
        "mean_reversion_5d": target_5d,
    }


def _market_forward_return(frame: pd.DataFrame, horizon: int) -> pd.Series:
    col = f"target_return_{horizon}d"
    if "SPY" in set(frame["symbol"]):
        spy = frame.loc[frame["symbol"] == "SPY", ["date", col]].set_index("date")[col]
        return frame["date"].map(spy).astype(float).fillna(frame.groupby("date")[col].transform("mean"))
    return frame.groupby("date")[col].transform("mean").astype(float)


def _fit_predict_score(
    train: pd.DataFrame,
    apply_frame: pd.DataFrame,
    feature_cols: list[str],
    target: pd.Series,
    base: pd.DataFrame,
    cfg: TrainingConfig,
) -> pd.DataFrame:
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=cfg.ridge_alpha, random_state=cfg.random_state))
    pipe.fit(train[feature_cols], target.to_numpy(dtype=float))
    out = base.copy()
    out["score"] = np.asarray(pipe.predict(apply_frame[feature_cols]), dtype=float)
    return out


def _mean_reversion_score(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["date", "symbol"]].copy()
    short_ret = frame.get("asset_ret_5", frame.get("asset_ret_1", pd.Series(0.0, index=frame.index))).astype(float)
    low_vol = frame.get("xs_rank_low_vol_20", frame.get("xs_rank_low_vol_5", pd.Series(0.5, index=frame.index))).astype(float)
    out["score"] = -short_ret + 0.15 * low_vol
    return out


def _trend_score(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["date", "symbol"]].copy()
    ret_long = frame.get("asset_ret_60", frame.get("asset_ret_20", pd.Series(0.0, index=frame.index))).astype(float)
    ma_gap = frame.get("asset_ma_gap_60", frame.get("asset_ma_gap_20", pd.Series(0.0, index=frame.index))).astype(float)
    low_vol = frame.get("xs_rank_low_vol_20", frame.get("xs_rank_low_vol_5", pd.Series(0.5, index=frame.index))).astype(float)
    out["score"] = 0.60 * ret_long + 0.25 * ma_gap + 0.15 * low_vol
    return out


def _sharpe_score(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["date", "symbol"]].copy()
    ret = frame.get("asset_ret_20", frame.get("asset_ret_5", pd.Series(0.0, index=frame.index))).astype(float)
    vol = frame.get("asset_vol_20", frame.get("asset_vol_5", pd.Series(0.01, index=frame.index))).astype(float).abs()
    out["score"] = ret / vol.clip(lower=1e-4)
    return out
