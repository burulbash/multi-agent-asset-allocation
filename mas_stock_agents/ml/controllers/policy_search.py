from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.config import ControllerConfig, MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.common import blend_returns, blend_weight_frames, metrics_from_returns, objective


def _candidate_subsets(agents: list[str], max_size: int) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    for size in range(2, min(max_size, len(agents)) + 1):
        out.extend(itertools.combinations(agents, size))
    return out or [tuple(agents)]


def _sample_simplex(rng: np.random.Generator, n: int) -> np.ndarray:
    raw = rng.gamma(shape=1.0, scale=1.0, size=n)
    return raw / max(float(raw.sum()), 1e-12)


def search_blend_on_returns(
    agent_returns: pd.DataFrame,
    agents: list[str],
    cfg: ControllerConfig,
    seed: int,
    diversity_penalty: float = 0.0,
) -> tuple[list[str], np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    subsets = _candidate_subsets(agents, cfg.max_blend_agents)
    trials: list[dict[str, object]] = []
    best_score = -np.inf
    best_agents = list(subsets[0])
    best_weights = np.ones(len(best_agents), dtype=float) / len(best_agents)
    for trial in range(max(1, cfg.random_search_trials)):
        subset = list(subsets[int(rng.integers(0, len(subsets)))])
        weights = _sample_simplex(rng, len(subset))
        rets = blend_returns(agent_returns, subset, weights)
        corr_penalty = diversity_penalty * _average_pairwise_corr(agent_returns, subset)
        metrics = objective_metrics = objective(_metrics_for_search(rets), cfg.turnover_penalty) - corr_penalty
        trials.append(
            {
                "trial": trial,
                "agents": "|".join(subset),
                "weights": "|".join(f"{x:.6f}" for x in weights),
                "objective": metrics,
                "correlation_penalty": corr_penalty,
            }
        )
        if objective_metrics > best_score:
            best_score = objective_metrics
            best_agents = subset
            best_weights = weights
    return best_agents, best_weights, pd.DataFrame(trials)


def _average_pairwise_corr(agent_returns: pd.DataFrame, agents: list[str]) -> float:
    if len(agents) < 2:
        return 0.0
    corr = agent_returns[agents].corr().abs().fillna(0.0)
    values = corr.to_numpy(dtype=float)
    upper = values[np.triu_indices_from(values, k=1)]
    return float(np.mean(upper)) if len(upper) else 0.0


def _pareto_filter_agents(agent_returns: pd.DataFrame, agents: list[str], min_agents: int) -> list[str]:
    rows = []
    for agent in agents:
        metrics = metrics_from_returns(pd.Series(agent_returns[agent].to_numpy(dtype=float), index=pd.to_datetime(agent_returns["date"])))
        rows.append(
            {
                "agent": agent,
                "sharpe": float(metrics.get("sharpe", 0.0)),
                "cagr": float(metrics.get("cagr", 0.0)),
                "calmar": float(metrics.get("calmar", 0.0)),
                "drawdown_score": -abs(float(metrics.get("max_drawdown", 0.0))),
            }
        )
    table = pd.DataFrame(rows)
    keep = []
    metric_cols = ["sharpe", "cagr", "calmar", "drawdown_score"]
    for _, row in table.iterrows():
        others = table[table["agent"] != row["agent"]]
        dominated = ((others[metric_cols] >= row[metric_cols]).all(axis=1) & (others[metric_cols] > row[metric_cols]).any(axis=1)).any()
        if not dominated:
            keep.append(str(row["agent"]))
    if len(keep) >= min_agents:
        return keep
    table["score"] = table[metric_cols].sum(axis=1)
    return table.sort_values("score", ascending=False)["agent"].head(min_agents).astype(str).tolist()


def _metrics_for_search(returns: pd.Series) -> dict[str, float]:
    nav = pd.DataFrame({"date": pd.to_datetime(returns.index).strftime("%Y-%m-%d"), "net_return": returns.to_numpy(dtype=float)})
    nav["nav"] = (1.0 + nav["net_return"]).cumprod()
    nav["turnover"] = 0.0
    nav["exposure"] = 1.0
    nav["cash_weight"] = 0.0
    from mas_stock_agents.ml.backtesting.accounting import compute_metrics

    return compute_metrics(nav)


def run_random_simplex_validated(
    valid_agent_returns: pd.DataFrame,
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame]:
    agents = [c for c in valid_agent_returns.columns if c != "date"]
    best_agents, best_weights, trials = search_blend_on_returns(valid_agent_returns, agents, controller_cfg, seed)
    blended = blend_weight_frames(test_weights, best_agents, best_weights)
    result = run_backtest(
        test_returns,
        blended,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=1.0,
    )
    spec = pd.DataFrame({"agent": best_agents, "blend_weight": best_weights})
    return result, trials, spec


def run_diversity_aware_validated(
    valid_agent_returns: pd.DataFrame,
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame]:
    agents = [c for c in valid_agent_returns.columns if c != "date"]
    best_agents, best_weights, trials = search_blend_on_returns(
        valid_agent_returns, agents, controller_cfg, seed, diversity_penalty=controller_cfg.correlation_penalty
    )
    blended = blend_weight_frames(test_weights, best_agents, best_weights)
    result = run_backtest(
        test_returns,
        blended,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=1.0,
    )
    spec = pd.DataFrame({"agent": best_agents, "blend_weight": best_weights})
    return result, trials, spec


def run_pareto_filtered_validated(
    valid_agent_returns: pd.DataFrame,
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame]:
    agents = [c for c in valid_agent_returns.columns if c != "date"]
    filtered_agents = _pareto_filter_agents(valid_agent_returns, agents, min_agents=max(2, controller_cfg.max_blend_agents))
    best_agents, best_weights, trials = search_blend_on_returns(
        valid_agent_returns, filtered_agents, controller_cfg, seed, diversity_penalty=controller_cfg.correlation_penalty
    )
    blended = blend_weight_frames(test_weights, best_agents, best_weights)
    result = run_backtest(
        test_returns,
        blended,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=1.0,
    )
    spec = pd.DataFrame({"agent": best_agents, "blend_weight": best_weights, "pareto_pool": "|".join(filtered_agents)})
    return result, trials, spec


def run_random_simplex_walk_forward(
    all_agent_returns: pd.DataFrame,
    all_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
) -> tuple[BacktestResult, pd.DataFrame]:
    test_dates = pd.to_datetime(test_returns["date"]).sort_values().to_list()
    agents = [c for c in all_agent_returns.columns if c != "date"]
    chosen: list[dict[str, object]] = []
    rows: list[pd.DataFrame] = []
    rng = np.random.default_rng(seed)
    for period, date in enumerate(test_dates):
        history = all_agent_returns.loc[pd.to_datetime(all_agent_returns["date"]) < pd.Timestamp(date)]
        if len(history) < 20:
            subset = agents
            coeffs = np.ones(len(agents), dtype=float) / len(agents)
        else:
            subset, coeffs, _ = search_blend_on_returns(history, agents, controller_cfg, int(rng.integers(0, 1_000_000)))
        local = blend_weight_frames(all_weights, subset, coeffs, dates=[pd.Timestamp(date)])
        rows.append(local)
        chosen.append(
            {
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "agents": "|".join(subset),
                "weights": "|".join(f"{x:.6f}" for x in coeffs),
                "period": period,
            }
        )
    blended = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    result = run_backtest(
        test_returns,
        blended,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=1.0,
    )
    return result, pd.DataFrame(chosen)
