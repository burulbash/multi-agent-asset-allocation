from __future__ import annotations

import logging
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.config import ControllerConfig, MethodMetadata, PortfolioConfig
from mas_stock_agents.ml.controllers.common import objective

LOGGER = logging.getLogger(__name__)


def build_marl_state(history: pd.DataFrame, agents: list[str], previous_allocation: np.ndarray, window: int = 20) -> np.ndarray:
    if history.empty:
        means = np.zeros(len(agents), dtype=float)
        vols = np.zeros(len(agents), dtype=float)
        drawdowns = np.zeros(len(agents), dtype=float)
    else:
        local = history[agents].tail(window).fillna(0.0)
        means = local.mean().to_numpy(dtype=float)
        vols = local.std(ddof=0).fillna(0.0).to_numpy(dtype=float)
        wealth = (1.0 + history[agents].fillna(0.0)).cumprod()
        drawdowns = (wealth / wealth.cummax() - 1.0).tail(1).fillna(0.0).to_numpy(dtype=float).ravel()
    return np.concatenate([means, vols, drawdowns, np.asarray(previous_allocation, dtype=float), np.array([1.0])]).astype(np.float32)


def _levels_to_weights(levels: np.ndarray) -> np.ndarray:
    levels = np.maximum(np.asarray(levels, dtype=float), 0.0)
    total = float(levels.sum())
    if total <= 1e-12:
        return np.zeros_like(levels)
    if total > 1.0:
        levels = levels / total
    return levels


def _evaluate_agents(
    agents_q: Sequence[Any],
    returns: pd.DataFrame,
    agents: list[str],
    action_levels: list[float],
    past_history: pd.DataFrame,
    rng: np.random.Generator,
    greedy: bool,
) -> tuple[pd.DataFrame, pd.Series]:
    history = past_history.copy()
    previous = np.zeros(len(agents), dtype=float)
    alloc_rows: list[dict[str, float | str]] = []
    realized: list[float] = []
    for _, row in returns.iterrows():
        state = build_marl_state(history, agents, previous)
        actions = [agent.act(state, rng, greedy=greedy) for agent in agents_q]
        levels = np.asarray([action_levels[a] for a in actions], dtype=float)
        weights = _levels_to_weights(levels)
        current = row[agents].to_numpy(dtype=float)
        port_ret = float(np.dot(weights, current))
        date = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
        alloc_rows.append({"date": date, **{name: float(weight) for name, weight in zip(agents, weights, strict=False)}})
        realized.append(port_ret)
        history = pd.concat(
            [
                history,
                pd.DataFrame([{**{"date": row["date"]}, **{name: float(value) for name, value in zip(agents, current, strict=False)}}]),
            ],
            ignore_index=True,
        )
        previous = weights
    index = pd.to_datetime(returns["date"])
    return pd.DataFrame(alloc_rows), pd.Series(realized, index=index)


def _allocation_to_asset_weights(agent_alloc: pd.DataFrame, base_weights: dict[str, pd.DataFrame], agents: list[str]) -> pd.DataFrame:
    symbols = [c for c in next(iter(base_weights.values())).columns if c != "date"]
    frames = {name: base_weights[name].assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date") for name in agents}
    rows: list[dict[str, float | str]] = []
    for _, row in agent_alloc.iterrows():
        date = pd.Timestamp(row["date"])
        values = np.zeros(len(symbols), dtype=float)
        for agent in agents:
            if date in frames[agent].index:
                values += float(row[agent]) * frames[agent].loc[date, symbols].to_numpy(dtype=float)
        rows.append({"date": date.strftime("%Y-%m-%d"), **{symbol: float(value) for symbol, value in zip(symbols, values, strict=False)}})
    return pd.DataFrame(rows)


def train_marl_idqn_controller(
    train_agent_returns: pd.DataFrame,
    valid_agent_returns: pd.DataFrame,
    test_agent_returns: pd.DataFrame,
    all_base_weights: dict[str, pd.DataFrame],
    test_asset_returns: pd.DataFrame,
    metadata: MethodMetadata,
    portfolio_cfg: PortfolioConfig,
    controller_cfg: ControllerConfig,
) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        import torch

        from mas_stock_agents.rl.dqn import DQNAgent
        from mas_stock_agents.rl.replay import ReplayBuffer
    except ImportError as exc:
        raise RuntimeError("Torch DQN modules are required for MARL controller") from exc

    agents = _select_marl_agents(
        valid_agent_returns, [c for c in train_agent_returns.columns if c != "date"], controller_cfg.max_blend_agents
    )
    LOGGER.info("Training MARL controller on policy agents: %s", ", ".join(agents))
    train_agent_returns = train_agent_returns[["date", *agents]].copy()
    valid_agent_returns = valid_agent_returns[["date", *agents]].copy()
    test_agent_returns = test_agent_returns[["date", *agents]].copy()
    state_dim = len(agents) * 4 + 1
    action_dim = len(controller_cfg.marl_action_levels)
    seed_rows: list[dict[str, float | int]] = []
    action_rows: list[pd.DataFrame] = []
    reward_rows: list[pd.DataFrame] = []

    for seed in controller_cfg.marl_seeds:
        LOGGER.info("Training MARL seed %s", seed)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        dqn_agents = [
            DQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                gamma=controller_cfg.marl_gamma,
                lr=controller_cfg.marl_lr,
                tau=controller_cfg.marl_target_tau,
                epsilon_start=controller_cfg.marl_epsilon_start,
                epsilon_end=controller_cfg.marl_epsilon_end,
                epsilon_decay=controller_cfg.marl_epsilon_decay,
            )
            for _ in agents
        ]
        buffers = [ReplayBuffer(controller_cfg.marl_buffer_size, state_dim) for _ in agents]
        best_state: list[Any] = [deepcopy(agent.online.state_dict()) for agent in dqn_agents]
        best_valid_score = -np.inf
        train_rewards: list[dict[str, float | int]] = []
        for episode in range(controller_cfg.marl_episodes):
            history = pd.DataFrame(columns=["date", *agents])
            previous = np.zeros(len(agents), dtype=float)
            nav = 1.0
            peak = 1.0
            ep_reward = 0.0
            for idx, row in train_agent_returns.iterrows():
                state = build_marl_state(history, agents, previous)
                actions = [agent.act(state, rng, greedy=False) for agent in dqn_agents]
                levels = np.asarray([controller_cfg.marl_action_levels[a] for a in actions], dtype=float)
                weights = _levels_to_weights(levels)
                current = row[agents].to_numpy(dtype=float)
                port_ret = float(np.dot(weights, current))
                nav *= 1.0 + port_ret
                peak = max(peak, nav)
                drawdown = nav / max(peak, 1e-12) - 1.0
                turnover = float(np.abs(weights - previous).sum())
                concentration = float(np.sum(weights**2))
                global_reward = (
                    port_ret
                    - controller_cfg.drawdown_penalty * abs(drawdown)
                    - controller_cfg.turnover_penalty * turnover
                    - 0.01 * concentration
                )
                history_row = {**{"date": row["date"]}, **{name: float(value) for name, value in zip(agents, current, strict=False)}}
                if history.empty:
                    next_history = pd.DataFrame([history_row], columns=["date", *agents])
                else:
                    next_history = pd.concat([history, pd.DataFrame([history_row])], ignore_index=True)
                next_state = build_marl_state(next_history, agents, weights)
                done = idx == len(train_agent_returns) - 1
                for i, buffer in enumerate(buffers):
                    local_advantage = float(weights[i] * current[i] - port_ret / max(len(agents), 1))
                    buffer.push(state, actions[i], global_reward + 0.20 * local_advantage, next_state, done)
                    if len(buffer) >= max(controller_cfg.marl_batch_size, controller_cfg.marl_warmup_steps):
                        dqn_agents[i].update(buffer.sample(controller_cfg.marl_batch_size, rng))
                history = next_history
                previous = weights
                ep_reward += global_reward
            for agent in dqn_agents:
                agent.step_epsilon()
            valid_alloc, valid_rets = _evaluate_agents(
                dqn_agents, valid_agent_returns, agents, controller_cfg.marl_action_levels, train_agent_returns, rng, greedy=True
            )
            valid_score = objective(_series_metrics(valid_rets), controller_cfg.turnover_penalty)
            if valid_score > best_valid_score:
                best_valid_score = valid_score
                best_state = [deepcopy(agent.online.state_dict()) for agent in dqn_agents]
            train_rewards.append({"seed": int(seed), "episode": episode + 1, "train_reward": ep_reward, "valid_objective": valid_score})
        for agent, state_dict in zip(dqn_agents, best_state, strict=False):
            agent.online.load_state_dict(state_dict)
            agent.target.load_state_dict(state_dict)
        test_alloc, test_rets = _evaluate_agents(
            dqn_agents,
            test_agent_returns,
            agents,
            controller_cfg.marl_action_levels,
            pd.concat([train_agent_returns, valid_agent_returns], ignore_index=True),
            rng,
            greedy=True,
        )
        seed_metrics = _series_metrics(test_rets)
        seed_rows.append({"seed": int(seed), "validation_objective": float(best_valid_score), **seed_metrics})
        local_actions = test_alloc.copy()
        local_actions["seed"] = int(seed)
        action_rows.append(local_actions)
        reward_rows.append(pd.DataFrame(train_rewards))

    allocations = pd.concat(action_rows, ignore_index=True)
    avg_alloc = allocations.groupby("date", as_index=False)[agents].mean()
    asset_weights = _allocation_to_asset_weights(avg_alloc, all_base_weights, agents)
    result = run_backtest(
        test_asset_returns,
        asset_weights,
        metadata=metadata,
        cost_bps=portfolio_cfg.transaction_cost_bps,
        cash_rate=portfolio_cfg.cash_rate,
        normalize_to_full_exposure=False,
        max_weight=portfolio_cfg.max_weight,
    )
    return result, pd.DataFrame(seed_rows), allocations, pd.concat(reward_rows, ignore_index=True)


def _select_marl_agents(valid_returns: pd.DataFrame, agents: list[str], max_agents: int) -> list[str]:
    if len(agents) <= max_agents:
        return agents
    scored = []
    for agent in agents:
        series = pd.Series(valid_returns[agent].to_numpy(dtype=float), index=pd.to_datetime(valid_returns["date"]))
        scored.append((objective(_series_metrics(series), turnover_penalty=0.0), agent))
    return [agent for _, agent in sorted(scored, reverse=True)[: max(2, int(max_agents))]]


def _series_metrics(returns: pd.Series) -> dict[str, float]:
    nav = pd.DataFrame({"date": pd.to_datetime(returns.index).strftime("%Y-%m-%d"), "net_return": returns.to_numpy(dtype=float)})
    nav["nav"] = (1.0 + nav["net_return"]).cumprod()
    nav["turnover"] = 0.0
    nav["exposure"] = 1.0
    nav["cash_weight"] = 0.0
    from mas_stock_agents.ml.backtesting.accounting import compute_metrics

    return compute_metrics(nav)
