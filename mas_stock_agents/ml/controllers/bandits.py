from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.config import ControllerConfig, MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.champion import DEFAULT_CHAMPIONS, return_objective
from mas_stock_agents.ml.controllers.common import blend_weight_frames, metrics_from_returns


def ucb_scores(history: pd.DataFrame, agents: list[str], step: int, exploration: float = 0.5) -> np.ndarray:
    if history.empty:
        return np.ones(len(agents), dtype=float)
    means = history[agents].mean().to_numpy(dtype=float)
    counts = np.maximum(history[agents].notna().sum().to_numpy(dtype=float), 1.0)
    bonus = exploration * np.sqrt(np.log(max(step, 2)) / counts)
    return means + bonus


def run_online_hedge_ml_only(
    valid_agent_returns: pd.DataFrame,
    test_agent_returns: pd.DataFrame,
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame]:
    agents = [
        agent
        for agent in DEFAULT_CHAMPIONS
        if agent in valid_agent_returns.columns and agent in test_agent_returns.columns and agent in test_weights
    ]
    if len(agents) < 2:
        agents = [
            agent
            for agent in valid_agent_returns.columns
            if agent != "date" and agent in test_agent_returns.columns and agent in test_weights
        ]
    if len(agents) < 2:
        raise ValueError("online hedge requires at least two agents")

    eta_rows = []
    best_eta = float(controller_cfg.online_hedge_eta_grid[0])
    best_score = -np.inf
    for eta in controller_cfg.online_hedge_eta_grid:
        returns = _hedge_returns(valid_agent_returns, agents, float(eta), controller_cfg.online_hedge_reward_scale)
        metrics = metrics_from_returns(returns)
        score = return_objective(metrics)
        eta_rows.append({"eta": float(eta), "selection_score": score, **metrics})
        if score > best_score:
            best_score = score
            best_eta = float(eta)

    allocation_rows, blended = _hedge_test_weights(
        valid_agent_returns,
        test_agent_returns,
        test_weights,
        agents,
        best_eta,
        controller_cfg.online_hedge_reward_scale,
    )
    result = run_backtest(
        test_returns,
        blended,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=portfolio_cfg.max_weight,
    )
    spec = pd.DataFrame(eta_rows).sort_values("selection_score", ascending=False).assign(selected_eta=best_eta)
    return result, spec, pd.DataFrame(allocation_rows)


def _hedge_returns(agent_returns: pd.DataFrame, agents: list[str], eta: float, reward_scale: float) -> pd.Series:
    log_weights = np.zeros(len(agents), dtype=float)
    rows = []
    dates = pd.to_datetime(agent_returns["date"])
    values = agent_returns[agents].to_numpy(dtype=float)
    for date, returns in zip(dates, values, strict=False):
        alloc = _softmax(log_weights)
        rows.append((date, float(np.dot(alloc, returns))))
        log_weights += eta * reward_scale * returns
    return pd.Series([value for _, value in rows], index=[date for date, _ in rows])


def _hedge_test_weights(
    valid_returns: pd.DataFrame,
    test_returns: pd.DataFrame,
    weights: dict[str, pd.DataFrame],
    agents: list[str],
    eta: float,
    reward_scale: float,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    log_weights = reward_scale * eta * valid_returns[agents].to_numpy(dtype=float).sum(axis=0)
    rows: list[dict[str, object]] = []
    blended_rows: list[pd.DataFrame] = []
    ordered = test_returns.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date")
    for _, row in ordered.iterrows():
        date = pd.Timestamp(row["date"])
        alloc = _softmax(log_weights)
        blended_rows.append(blend_weight_frames(weights, agents, alloc, dates=[date]))
        rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "eta": eta,
                **{agent: float(weight) for agent, weight in zip(agents, alloc, strict=False)},
            }
        )
        log_weights += eta * reward_scale * row[agents].to_numpy(dtype=float)
    return rows, pd.concat(blended_rows, ignore_index=True)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - float(np.max(scores))
    raw = np.exp(shifted)
    return raw / max(float(raw.sum()), 1e-12)
