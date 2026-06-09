from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.config import ControllerConfig, MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.common import blend_returns, blend_weight_frames, metrics_from_returns

DEFAULT_CHAMPIONS = [
    "tabular_mlp_rank_21d",
    "tabular_mlp_rank_multihorizon",
    "temporal_transformer_rank_multihorizon",
    "residual_alpha_rank_21d",
    "mh_ridge_21d",
    "supervised_ridge",
]

DEFAULT_SATELLITES = [
    "residual_alpha_rank_21d",
    "tabular_mlp_rank_multihorizon",
    "temporal_transformer_rank_multihorizon",
    "downside_safe_rank_21d",
    "volatility_adjusted_rank_21d",
    "trend_rank_63d",
    "sharpe_rank_21d",
    "graph_temporal_rank_21d_corr",
    "equal_weight",
]


def return_objective(metrics: dict[str, float]) -> float:
    return (
        0.40 * float(metrics.get("cagr", 0.0))
        + 0.30 * float(metrics.get("sharpe", 0.0))
        + 0.15 * float(metrics.get("calmar", 0.0))
        - 0.10 * abs(float(metrics.get("max_drawdown", 0.0)))
        - 0.05 * float(metrics.get("avg_turnover", 0.0))
    )


def stability_objective(metrics: dict[str, float]) -> float:
    return (
        0.30 * float(metrics.get("sharpe", 0.0))
        + 0.25 * float(metrics.get("calmar", 0.0))
        + 0.20 * float(metrics.get("cagr", 0.0))
        - 0.15 * abs(float(metrics.get("max_drawdown", 0.0)))
        - 0.05 * float(metrics.get("volatility", 0.0))
        - 0.05 * float(metrics.get("avg_turnover", 0.0))
    )


def run_best_validation_agent(
    valid_agent_returns: pd.DataFrame,
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
) -> tuple[BacktestResult, pd.DataFrame]:
    agents = _available_agents(valid_agent_returns, test_weights, DEFAULT_CHAMPIONS)
    if not agents:
        agents = _available_agents(valid_agent_returns, test_weights, [c for c in valid_agent_returns.columns if c != "date"])
    rows = []
    best_agent = agents[0]
    best_score = -np.inf
    for agent in agents:
        metrics = metrics_from_returns(
            pd.Series(valid_agent_returns[agent].to_numpy(dtype=float), index=pd.to_datetime(valid_agent_returns["date"]))
        )
        score = return_objective(metrics)
        rows.append({"agent": agent, "selection_score": score, **metrics})
        if score > best_score:
            best_score = score
            best_agent = agent
    result = run_backtest(
        test_returns,
        test_weights[best_agent],
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=portfolio_cfg.max_weight,
    )
    spec = pd.DataFrame(rows).sort_values("selection_score", ascending=False).assign(selected_agent=best_agent)
    return result, spec


def run_champion_plus_validated(
    valid_agent_returns: pd.DataFrame,
    test_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
    *,
    mode: str,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame]:
    champions = _available_agents(valid_agent_returns, test_weights, DEFAULT_CHAMPIONS)
    satellites = _available_agents(valid_agent_returns, test_weights, DEFAULT_SATELLITES)
    if not champions:
        raise ValueError("No champion candidates available")
    if not satellites:
        satellites = champions.copy()

    rng = np.random.default_rng(seed)
    objective_fn = return_objective if mode == "return" else stability_objective
    champion_grid = [float(x) for x in controller_cfg.champion_weight_grid]
    trials: list[dict[str, object]] = []
    best_score = -np.inf
    best_agents = [champions[0]]
    best_weights = np.ones(1, dtype=float)

    for trial in range(max(1, int(controller_cfg.random_search_trials))):
        champion = champions[int(rng.integers(0, len(champions)))]
        local_satellites = [agent for agent in satellites if agent != champion]
        max_satellites = min(int(controller_cfg.champion_max_satellites), len(local_satellites))
        if max_satellites <= 0:
            agents = [champion]
            weights = np.ones(1, dtype=float)
        else:
            count = int(rng.integers(1, max_satellites + 1))
            selected = list(rng.choice(local_satellites, size=count, replace=False))
            champion_weight = champion_grid[int(rng.integers(0, len(champion_grid)))]
            satellite_total = max(0.0, 1.0 - champion_weight)
            if satellite_total > count * controller_cfg.champion_satellite_max_weight + 1e-12:
                continue
            satellite_weights = _capped_simplex_sample(rng, count, satellite_total, controller_cfg.champion_satellite_max_weight)
            agents = [champion, *selected]
            weights = np.asarray([champion_weight, *satellite_weights], dtype=float)
            weights = weights / max(float(weights.sum()), 1e-12)
        rets = blend_returns(valid_agent_returns, agents, weights)
        metrics = metrics_from_returns(rets)
        score = objective_fn(metrics)
        trials.append(
            {
                "trial": trial,
                "mode": mode,
                "agents": "|".join(agents),
                "weights": "|".join(f"{x:.6f}" for x in weights),
                "champion": agents[0],
                "selection_score": score,
                **metrics,
            }
        )
        if score > best_score:
            best_score = score
            best_agents = agents
            best_weights = weights

    blended = blend_weight_frames(test_weights, best_agents, best_weights)
    result = run_backtest(
        test_returns,
        blended,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=portfolio_cfg.max_weight,
    )
    spec = pd.DataFrame(
        {
            "agent": best_agents,
            "blend_weight": best_weights,
            "mode": mode,
            "selection_score": best_score,
            "search_backend": "validation_random_champion_satellites",
        }
    )
    return result, pd.DataFrame(trials), spec


def run_smoothed_champion_validated(
    valid_agent_returns: pd.DataFrame,
    valid_returns: pd.DataFrame,
    all_weights: dict[str, pd.DataFrame],
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
) -> tuple[BacktestResult, pd.DataFrame]:
    champions = _available_agents(valid_agent_returns, all_weights, DEFAULT_CHAMPIONS)
    if not champions:
        raise ValueError("No champion candidates available")
    rows = []
    for agent in champions:
        for alpha in controller_cfg.champion_smoothing_grid:
            smoothed = smooth_weight_frame(all_weights[agent], float(alpha))
            valid_result = run_backtest(
                valid_returns,
                smoothed,
                metadata=metadata,
                cost_bps=portfolio_cfg.transaction_cost_bps,
                cash_rate=portfolio_cfg.cash_rate,
                normalize_to_full_exposure=True,
                max_weight=portfolio_cfg.max_weight,
            )
            score = return_objective(valid_result.metrics)
            rows.append({"agent": agent, "smoothing_alpha": float(alpha), "selection_score": score, **valid_result.metrics})
    selection_table = pd.DataFrame(rows)
    baseline = selection_table[selection_table["smoothing_alpha"] == 0.0].sort_values("selection_score", ascending=False).iloc[0]
    best_agent = str(baseline["agent"])
    baseline_score = float(baseline["selection_score"])
    eligible = selection_table[
        (selection_table["agent"] == best_agent)
        & (selection_table["selection_score"] >= baseline_score - float(controller_cfg.champion_smoothing_score_tolerance))
    ].copy()
    if eligible.empty:
        eligible = selection_table[(selection_table["agent"] == best_agent) & (selection_table["smoothing_alpha"] == 0.0)].copy()
    selected = eligible.sort_values(["avg_turnover", "smoothing_alpha"], ascending=[True, False]).iloc[0]
    best_alpha = float(selected["smoothing_alpha"])
    result = run_backtest(
        test_returns,
        smooth_weight_frame(all_weights[best_agent], best_alpha),
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=portfolio_cfg.max_weight,
    )
    spec = selection_table.sort_values("selection_score", ascending=False).assign(selected_agent=best_agent, selected_alpha=best_alpha)
    return result, spec


def smooth_weight_frame(weights: pd.DataFrame, alpha: float) -> pd.DataFrame:
    local = weights.copy()
    local["date"] = pd.to_datetime(local["date"])
    local = local.sort_values("date")
    symbols = [col for col in local.columns if col != "date"]
    previous: np.ndarray | None = None
    rows = []
    smooth_alpha = min(max(float(alpha), 0.0), 0.98)
    for _, row in local.iterrows():
        current = row[symbols].to_numpy(dtype=float)
        smoothed = current if previous is None else (1.0 - smooth_alpha) * current + smooth_alpha * previous
        previous = smoothed
        rows.append({"date": row["date"], **{symbol: float(value) for symbol, value in zip(symbols, smoothed, strict=False)}})
    return pd.DataFrame(rows)


def _available_agents(agent_returns: pd.DataFrame, weights: dict[str, pd.DataFrame], candidates: list[str]) -> list[str]:
    columns = set(agent_returns.columns) - {"date"}
    return [agent for agent in candidates if agent in columns and agent in weights]


def _capped_simplex_sample(rng: np.random.Generator, n: int, total: float, cap: float) -> np.ndarray:
    if n <= 0 or total <= 1e-12:
        return np.zeros(max(n, 0), dtype=float)
    if total > n * cap + 1e-12:
        raise ValueError("Infeasible capped satellite weights")
    for _ in itertools.repeat(None, 64):
        raw = rng.gamma(shape=1.0, scale=1.0, size=n)
        weights = raw / max(float(raw.sum()), 1e-12) * total
        if float(weights.max()) <= cap + 1e-12:
            return weights
    weights = np.full(n, total / n, dtype=float)
    return np.minimum(weights, cap)
