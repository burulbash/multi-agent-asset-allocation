from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, compute_metrics


def objective(metrics: dict[str, float], turnover_penalty: float = 0.05) -> float:
    return (
        float(metrics.get("sharpe", 0.0))
        + 0.15 * float(metrics.get("calmar", 0.0))
        + 0.20 * float(metrics.get("cagr", 0.0))
        - 0.10 * abs(float(metrics.get("max_drawdown", 0.0)))
        - turnover_penalty * float(metrics.get("avg_turnover", 0.0))
    )


def metrics_from_returns(returns: pd.Series) -> dict[str, float]:
    nav = pd.DataFrame(
        {
            "date": pd.to_datetime(returns.index).strftime("%Y-%m-%d"),
            "net_return": returns.to_numpy(dtype=float),
        }
    )
    nav["nav"] = (1.0 + nav["net_return"]).cumprod()
    nav["turnover"] = 0.0
    nav["exposure"] = 1.0
    nav["cash_weight"] = 0.0
    return compute_metrics(nav)


def blend_returns(agent_returns: pd.DataFrame, agents: list[str], weights: np.ndarray) -> pd.Series:
    local = agent_returns[["date", *agents]].dropna().copy()
    vals = local[agents].to_numpy(dtype=float)
    out = pd.Series(vals @ np.asarray(weights, dtype=float), index=pd.to_datetime(local["date"]))
    return out


def blend_weight_frames(
    weight_frames: dict[str, pd.DataFrame], agents: list[str], weights: np.ndarray, dates: list[pd.Timestamp] | None = None
) -> pd.DataFrame:
    symbols = [c for c in next(iter(weight_frames.values())).columns if c != "date"]
    base_dates = pd.to_datetime(next(iter(weight_frames.values()))["date"])
    if dates is None:
        dates = list(base_dates)
    out = pd.DataFrame(0.0, index=pd.DatetimeIndex(dates), columns=symbols)
    for agent, weight in zip(agents, weights, strict=False):
        w = weight_frames[agent].copy()
        w["date"] = pd.to_datetime(w["date"])
        w = w.set_index("date").reindex(out.index).fillna(0.0)
        out += float(weight) * w[symbols]
    return out.rename_axis("date").reset_index()


def agent_returns(results: dict[str, BacktestResult]) -> pd.DataFrame:
    out: pd.DataFrame | None = None
    for name, result in results.items():
        local = result.nav[["date", "net_return"]].rename(columns={"net_return": name})
        out = local if out is None else out.merge(local, on="date", how="inner")
    return pd.DataFrame() if out is None else out


def softmax_scores(scores: np.ndarray, temperature: float = 0.35) -> np.ndarray:
    z = np.asarray(scores, dtype=float)
    z = z - np.nanmax(z)
    raw = np.exp(z / max(temperature, 1e-6))
    return raw / max(float(raw.sum()), 1e-12)
