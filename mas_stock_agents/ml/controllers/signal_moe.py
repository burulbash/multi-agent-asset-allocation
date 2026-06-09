from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.backtesting.portfolio import returns_wide, weights_from_scores
from mas_stock_agents.ml.config import ControllerConfig, MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.champion import DEFAULT_CHAMPIONS, DEFAULT_SATELLITES, return_objective
from mas_stock_agents.ml.controllers.common import objective


def run_signal_moe_validated(
    score_tables: dict[str, pd.DataFrame],
    valid_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidates = sorted(name for name, scores in score_tables.items() if not scores.empty)
    return _run_signal_moe(
        candidates,
        score_tables,
        valid_frame,
        test_frame,
        test_returns,
        metadata,
        portfolio_cfg,
        controller_cfg,
        seed,
        aggressive=False,
    )


def run_signal_moe_aggressive_validated(
    score_tables: dict[str, pd.DataFrame],
    valid_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    preferred = [*DEFAULT_CHAMPIONS, *DEFAULT_SATELLITES]
    candidates = [name for name in dict.fromkeys(preferred) if name in score_tables and not score_tables[name].empty]
    if len(candidates) < 2:
        candidates = sorted(name for name, scores in score_tables.items() if not scores.empty)
    return _run_signal_moe(
        candidates,
        score_tables,
        valid_frame,
        test_frame,
        test_returns,
        metadata,
        portfolio_cfg,
        controller_cfg,
        seed,
        aggressive=True,
    )


def _run_signal_moe(
    candidates: list[str],
    score_tables: dict[str, pd.DataFrame],
    valid_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    test_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
    *,
    aggressive: bool,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if len(candidates) < 2:
        raise ValueError("signal MoE requires at least two score-producing agents")
    valid_dates = pd.to_datetime(valid_frame["date"]).unique()
    test_dates = pd.to_datetime(test_frame["date"]).unique()
    valid_scores = {name: _filter_dates(scores, valid_dates) for name, scores in score_tables.items() if name in candidates}
    test_scores = {name: _filter_dates(scores, test_dates) for name, scores in score_tables.items() if name in candidates}
    valid_returns = returns_wide(valid_frame)
    rng = np.random.default_rng(seed)
    subsets = _candidate_subsets(candidates, controller_cfg.signal_moe_max_signals)
    top_k_grid = [int(x) for x in controller_cfg.signal_moe_top_k_grid if int(x) > 0] or [portfolio_cfg.top_k]
    temp_grid = [float(x) for x in controller_cfg.signal_moe_temperature_grid if float(x) > 0.0] or [portfolio_cfg.allocation_temperature]

    trials: list[dict[str, object]] = []
    best_score = -np.inf
    best_agents = list(subsets[0])
    best_weights = np.ones(len(best_agents), dtype=float) / len(best_agents)
    best_top_k = int(portfolio_cfg.top_k)
    best_temperature = float(portfolio_cfg.allocation_temperature)
    for trial in range(max(1, int(controller_cfg.signal_moe_trials))):
        agents = list(subsets[int(rng.integers(0, len(subsets)))])
        weights = _sample_simplex(rng, len(agents))
        top_k = int(top_k_grid[int(rng.integers(0, len(top_k_grid)))])
        temperature = float(temp_grid[int(rng.integers(0, len(temp_grid)))])
        blended_scores = blend_score_tables(valid_scores, agents, weights)
        allocation = weights_from_scores(
            blended_scores,
            blended_scores["score"].to_numpy(dtype=float),
            top_k=top_k,
            max_weight=portfolio_cfg.max_weight,
            temperature=temperature,
        )
        result = run_backtest(
            valid_returns,
            allocation,
            metadata=metadata,
            cost_bps=portfolio_cfg.transaction_cost_bps,
            cash_rate=portfolio_cfg.cash_rate,
            normalize_to_full_exposure=True,
            max_weight=portfolio_cfg.max_weight,
        )
        corr_penalty = controller_cfg.correlation_penalty * _average_score_corr(valid_scores, agents)
        score = (
            return_objective(result.metrics) - corr_penalty
            if aggressive
            else objective(result.metrics, controller_cfg.turnover_penalty) - corr_penalty
        )
        trials.append(
            {
                "trial": trial,
                "signals": "|".join(agents),
                "signal_weights": "|".join(f"{x:.6f}" for x in weights),
                "top_k": top_k,
                "temperature": temperature,
                "objective": score,
                "correlation_penalty": corr_penalty,
            }
        )
        if score > best_score:
            best_score = score
            best_agents = agents
            best_weights = weights
            best_top_k = top_k
            best_temperature = temperature

    frozen_scores = blend_score_tables(test_scores, best_agents, best_weights)
    frozen_weights = weights_from_scores(
        frozen_scores,
        frozen_scores["score"].to_numpy(dtype=float),
        top_k=best_top_k,
        max_weight=portfolio_cfg.max_weight,
        temperature=best_temperature,
    )
    final = run_backtest(
        test_returns,
        frozen_weights,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=True,
        max_weight=portfolio_cfg.max_weight,
    )
    spec = pd.DataFrame(
        {
            "signal": best_agents,
            "signal_weight": best_weights,
            "selected_top_k": best_top_k,
            "selected_temperature": best_temperature,
            "selection_score": best_score,
            "search_backend": "random_signal_simplex_aggressive" if aggressive else "random_signal_simplex",
        }
    )
    frozen_scores = frozen_scores.assign(method=metadata.name)
    return final, pd.DataFrame(trials), spec, frozen_scores


def blend_score_tables(score_tables: dict[str, pd.DataFrame], agents: list[str], weights: np.ndarray) -> pd.DataFrame:
    pieces = []
    for agent, weight in zip(agents, weights, strict=False):
        local = _normalized_score_table(score_tables[agent]).rename(columns={"score": agent})
        local[agent] = local[agent] * float(weight)
        pieces.append(local)
    merged = pieces[0]
    for piece in pieces[1:]:
        merged = merged.merge(piece, on=["date", "symbol"], how="inner")
    score = merged[agents].sum(axis=1)
    return merged[["date", "symbol"]].assign(score=score.to_numpy(dtype=float))


def _normalized_score_table(scores: pd.DataFrame) -> pd.DataFrame:
    out = scores[["date", "symbol", "score"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out["score"] = out.groupby("date")["score"].transform(lambda s: s.rank(pct=True).fillna(0.5) - 0.5)
    return out


def _filter_dates(scores: pd.DataFrame, dates: np.ndarray) -> pd.DataFrame:
    wanted = set(pd.to_datetime(dates))
    out = scores.copy()
    out["date"] = pd.to_datetime(out["date"])
    return out[out["date"].isin(wanted)].reset_index(drop=True)


def _candidate_subsets(agents: list[str], max_size: int) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    upper = min(max(2, int(max_size)), len(agents))
    for size in range(2, upper + 1):
        out.extend(itertools.combinations(agents, size))
    return out or [tuple(agents)]


def _sample_simplex(rng: np.random.Generator, n: int) -> np.ndarray:
    raw = rng.gamma(shape=1.0, scale=1.0, size=n)
    return raw / max(float(raw.sum()), 1e-12)


def _average_score_corr(score_tables: dict[str, pd.DataFrame], agents: list[str]) -> float:
    if len(agents) < 2:
        return 0.0
    merged = None
    for agent in agents:
        local = _normalized_score_table(score_tables[agent]).rename(columns={"score": agent})
        merged = local if merged is None else merged.merge(local, on=["date", "symbol"], how="inner")
    if merged is None or len(merged) < 3:
        return 0.0
    corr = merged[agents].corr().abs().fillna(0.0).to_numpy(dtype=float)
    upper = corr[np.triu_indices_from(corr, k=1)]
    return float(np.mean(upper)) if len(upper) else 0.0
