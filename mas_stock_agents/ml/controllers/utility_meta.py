from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.config import ControllerConfig, MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.common import metrics_from_returns, objective


def run_utility_meta_controller(
    train_agent_returns: pd.DataFrame,
    valid_agent_returns: pd.DataFrame,
    test_agent_returns: pd.DataFrame,
    all_base_weights: dict[str, pd.DataFrame],
    test_asset_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
    seed: int,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    agents = [c for c in train_agent_returns.columns if c != "date"]
    train_rows = _build_meta_dataset(train_agent_returns, agents, controller_cfg)
    if train_rows.empty:
        raise ValueError("not enough train history for utility meta-controller")

    feature_cols = [c for c in train_rows.columns if c not in {"date", "agent", "target_utility"}]
    model = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.05, max_leaf_nodes=15, random_state=seed)
    model.fit(train_rows[feature_cols], train_rows["target_utility"])

    best_temp = _select_temperature(
        model,
        feature_cols,
        pd.concat([train_agent_returns, valid_agent_returns], ignore_index=True),
        valid_agent_returns,
        agents,
        controller_cfg,
    )
    test_alloc, test_agent_portfolio_returns = _online_allocate(
        model,
        feature_cols,
        pd.concat([train_agent_returns, valid_agent_returns], ignore_index=True),
        test_agent_returns,
        agents,
        best_temp,
        controller_cfg,
    )
    asset_weights = _datewise_blend(test_alloc, all_base_weights, agents)
    result = run_backtest(
        test_asset_returns,
        asset_weights,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=False,
        max_weight=portfolio_cfg.max_weight,
    )
    meta_dataset = train_rows.assign(split="train")
    valid_rows = _build_meta_dataset(pd.concat([train_agent_returns, valid_agent_returns], ignore_index=True), agents, controller_cfg)
    if not valid_rows.empty:
        meta_dataset = pd.concat([meta_dataset, valid_rows.assign(split="valid_context")], ignore_index=True)
    test_alloc = test_alloc.copy()
    test_alloc["controller_return"] = test_agent_portfolio_returns.to_numpy(dtype=float)
    spec = pd.DataFrame({"parameter": ["temperature"], "value": [best_temp]})
    return result, test_alloc, meta_dataset, spec


def _build_meta_dataset(agent_returns: pd.DataFrame, agents: list[str], cfg: ControllerConfig, min_history: int = 5) -> pd.DataFrame:
    local = agent_returns.copy()
    local["date"] = pd.to_datetime(local["date"])
    rows: list[dict[str, float | str]] = []
    for idx in range(min_history, len(local)):
        history = local.iloc[:idx]
        current = local.iloc[idx]
        for agent_index, agent in enumerate(agents):
            features = _agent_memory_features(history, agents, agent, agent_index, cfg)
            drawdown = float(features["agent_drawdown_20"])
            realized = float(current[agent])
            target = realized - cfg.drawdown_penalty * abs(min(0.0, drawdown))
            rows.append({"date": current["date"].strftime("%Y-%m-%d"), "agent": agent, **features, "target_utility": target})
    return pd.DataFrame(rows)


def _agent_memory_features(
    history: pd.DataFrame,
    agents: list[str],
    agent: str,
    agent_index: int,
    cfg: ControllerConfig,
) -> dict[str, float]:
    recent = history[agents].tail(20).fillna(0.0)
    series = recent[agent].to_numpy(dtype=float)
    mean_5 = float(np.mean(series[-5:])) if len(series) else 0.0
    mean_20 = float(np.mean(series)) if len(series) else 0.0
    vol_20 = float(np.std(series)) if len(series) else 0.0
    sharpe_20 = mean_20 / max(vol_20, 1e-6)
    wealth = np.cumprod(1.0 + series) if len(series) else np.ones(1)
    drawdown = float(wealth[-1] / max(float(np.max(wealth)), 1e-12) - 1.0)
    market = recent.mean(axis=1).to_numpy(dtype=float)
    corr = float(np.corrcoef(series, market)[0, 1]) if len(series) >= 3 and np.std(series) > 1e-8 and np.std(market) > 1e-8 else 0.0
    return {
        "agent_index": float(agent_index),
        "agent_return_5": mean_5,
        "agent_return_20": mean_20,
        "agent_vol_20": vol_20,
        "agent_sharpe_20": sharpe_20,
        "agent_drawdown_20": drawdown,
        "market_agent_return_5": float(np.mean(market[-5:])) if len(market) else 0.0,
        "market_agent_vol_20": float(np.std(market)) if len(market) else 0.0,
        "agent_corr_to_average": corr,
        "corr_penalty": cfg.correlation_penalty * corr,
    }


def _select_temperature(
    model: HistGradientBoostingRegressor,
    feature_cols: list[str],
    past_history: pd.DataFrame,
    valid_agent_returns: pd.DataFrame,
    agents: list[str],
    cfg: ControllerConfig,
) -> float:
    best_temp = cfg.utility_temperature_grid[0]
    best_score = -np.inf
    train_context = past_history.loc[pd.to_datetime(past_history["date"]) < pd.to_datetime(valid_agent_returns["date"]).min()]
    for temp in cfg.utility_temperature_grid:
        _, returns = _online_allocate(model, feature_cols, train_context, valid_agent_returns, agents, float(temp), cfg)
        score = objective(metrics_from_returns(returns), cfg.turnover_penalty)
        if score > best_score:
            best_score = score
            best_temp = float(temp)
    return best_temp


def _online_allocate(
    model: HistGradientBoostingRegressor,
    feature_cols: list[str],
    past_history: pd.DataFrame,
    future_returns: pd.DataFrame,
    agents: list[str],
    temperature: float,
    cfg: ControllerConfig,
) -> tuple[pd.DataFrame, pd.Series]:
    history = past_history.copy()
    history["date"] = pd.to_datetime(history["date"])
    allocation_rows: list[dict[str, float | str]] = []
    realized_returns: list[float] = []
    dates: list[pd.Timestamp] = []
    for _, row in future_returns.iterrows():
        feature_rows = [_agent_memory_features(history, agents, agent, i, cfg) for i, agent in enumerate(agents)]
        x = pd.DataFrame(feature_rows)[feature_cols]
        utility = np.asarray(model.predict(x), dtype=float)
        utility -= np.asarray([features["corr_penalty"] for features in feature_rows], dtype=float)
        weights = _utility_to_weights(utility, temperature, cfg.utility_cash_threshold)
        current = row[agents].to_numpy(dtype=float)
        realized = float(np.dot(weights, current))
        date = pd.Timestamp(row["date"])
        allocation_rows.append(
            {"date": date.strftime("%Y-%m-%d"), **{agent: float(weight) for agent, weight in zip(agents, weights, strict=True)}}
        )
        realized_returns.append(realized)
        dates.append(date)
        history = pd.concat(
            [history, pd.DataFrame([{**{"date": date}, **{agent: float(value) for agent, value in zip(agents, current, strict=True)}}])],
            ignore_index=True,
        )
    return pd.DataFrame(allocation_rows), pd.Series(realized_returns, index=pd.DatetimeIndex(dates))


def _utility_to_weights(utility: np.ndarray, temperature: float, cash_threshold: float) -> np.ndarray:
    z = np.asarray(utility, dtype=float)
    z = z - float(np.nanmax(z))
    raw = np.exp(z / max(float(temperature), 1e-6))
    weights = raw / max(float(raw.sum()), 1e-12)
    if float(np.nanmean(utility)) < cash_threshold:
        scale = 0.50 + 0.50 * float(np.mean(utility > cash_threshold))
        weights *= scale
    return weights


def _datewise_blend(agent_alloc: pd.DataFrame, all_base_weights: dict[str, pd.DataFrame], agents: list[str]) -> pd.DataFrame:
    symbols = [c for c in next(iter(all_base_weights.values())).columns if c != "date"]
    base = {agent: all_base_weights[agent].assign(date=lambda df: pd.to_datetime(df["date"])).set_index("date") for agent in agents}
    rows: list[dict[str, float | str]] = []
    for _, row in agent_alloc.iterrows():
        date = pd.Timestamp(row["date"])
        values = np.zeros(len(symbols), dtype=float)
        for agent in agents:
            if date in base[agent].index:
                values += float(row[agent]) * base[agent].loc[date, symbols].to_numpy(dtype=float)
        rows.append({"date": date.strftime("%Y-%m-%d"), **{symbol: float(value) for symbol, value in zip(symbols, values, strict=True)}})
    return pd.DataFrame(rows)
