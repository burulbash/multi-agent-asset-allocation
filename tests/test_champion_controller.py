from __future__ import annotations

import pandas as pd

from mas_stock_agents.ml.backtesting.portfolio import returns_wide
from mas_stock_agents.ml.config import ControllerConfig, PortfolioConfig
from mas_stock_agents.ml.controllers.bandits import run_online_hedge_ml_only
from mas_stock_agents.ml.controllers.champion import run_best_validation_agent, run_champion_plus_validated, run_smoothed_champion_validated
from mas_stock_agents.ml.registry import default_registry


def _weights(dates: pd.DatetimeIndex, symbol: str) -> pd.DataFrame:
    rows = []
    for date in dates:
        rows.append({"date": date, "AAA": 1.0 if symbol == "AAA" else 0.0, "BBB": 1.0 if symbol == "BBB" else 0.0})
    return pd.DataFrame(rows)


def test_best_validation_agent_selects_without_test_returns() -> None:
    valid_dates = pd.date_range("2020-01-01", periods=8, freq="B")
    test_dates = pd.date_range("2020-02-01", periods=8, freq="B")
    valid_returns = pd.DataFrame(
        {
            "date": valid_dates,
            "tabular_mlp_rank_21d": [0.01] * len(valid_dates),
            "residual_alpha_rank_21d": [0.001] * len(valid_dates),
        }
    )
    test_frame = pd.DataFrame(
        [
            {"date": date, "symbol": symbol, "next_return_1d": 0.01 if symbol == "AAA" else 0.0}
            for date in test_dates
            for symbol in ["AAA", "BBB"]
        ]
    )
    test_weights = {
        "tabular_mlp_rank_21d": _weights(test_dates, "AAA"),
        "residual_alpha_rank_21d": _weights(test_dates, "BBB"),
    }
    result, spec = run_best_validation_agent(
        valid_returns,
        test_weights,
        returns_wide(test_frame),
        default_registry().require("controller_best_validation_agent"),
        PortfolioConfig(top_k=1, max_weight=1.0, transaction_cost_bps=0.0),
    )
    assert result.metadata.uses_test_for_selection is False
    assert spec["selected_agent"].iloc[0] == "tabular_mlp_rank_21d"
    assert result.metrics["total_return"] > 0.0


def test_champion_plus_controller_keeps_champion_core() -> None:
    valid_dates = pd.date_range("2020-01-01", periods=8, freq="B")
    test_dates = pd.date_range("2020-02-01", periods=8, freq="B")
    valid_returns = pd.DataFrame(
        {
            "date": valid_dates,
            "tabular_mlp_rank_21d": [0.01] * len(valid_dates),
            "residual_alpha_rank_21d": [0.004] * len(valid_dates),
            "downside_safe_rank_21d": [0.002] * len(valid_dates),
        }
    )
    test_frame = pd.DataFrame(
        [
            {"date": date, "symbol": symbol, "next_return_1d": 0.01 if symbol == "AAA" else 0.001}
            for date in test_dates
            for symbol in ["AAA", "BBB"]
        ]
    )
    test_weights = {
        "tabular_mlp_rank_21d": _weights(test_dates, "AAA"),
        "residual_alpha_rank_21d": _weights(test_dates, "BBB"),
        "downside_safe_rank_21d": _weights(test_dates, "BBB"),
    }
    result, trials, spec = run_champion_plus_validated(
        valid_returns,
        test_weights,
        returns_wide(test_frame),
        default_registry().require("controller_mas_champion_plus_return_validated"),
        PortfolioConfig(top_k=1, max_weight=1.0, transaction_cost_bps=0.0),
        ControllerConfig(random_search_trials=8, champion_weight_grid=[0.85], champion_max_satellites=1),
        seed=11,
        mode="return",
    )
    assert result.metadata.uses_test_for_selection is False
    assert not trials.empty
    assert spec.loc[spec["agent"] == "tabular_mlp_rank_21d", "blend_weight"].iloc[0] >= 0.85


def test_online_hedge_ml_only_uses_past_test_returns_only() -> None:
    valid_dates = pd.date_range("2020-01-01", periods=8, freq="B")
    test_dates = pd.date_range("2020-02-01", periods=8, freq="B")
    valid_returns = pd.DataFrame(
        {
            "date": valid_dates,
            "tabular_mlp_rank_21d": [0.01] * len(valid_dates),
            "residual_alpha_rank_21d": [0.001] * len(valid_dates),
        }
    )
    test_agent_returns = pd.DataFrame(
        {
            "date": test_dates,
            "tabular_mlp_rank_21d": [0.01] * len(test_dates),
            "residual_alpha_rank_21d": [0.001] * len(test_dates),
        }
    )
    test_frame = pd.DataFrame(
        [
            {"date": date, "symbol": symbol, "next_return_1d": 0.01 if symbol == "AAA" else 0.001}
            for date in test_dates
            for symbol in ["AAA", "BBB"]
        ]
    )
    test_weights = {
        "tabular_mlp_rank_21d": _weights(test_dates, "AAA"),
        "residual_alpha_rank_21d": _weights(test_dates, "BBB"),
    }
    result, spec, allocations = run_online_hedge_ml_only(
        valid_returns,
        test_agent_returns,
        test_weights,
        returns_wide(test_frame),
        default_registry().require("controller_online_hedge_ml_only"),
        PortfolioConfig(top_k=1, max_weight=1.0, transaction_cost_bps=0.0),
        ControllerConfig(online_hedge_eta_grid=[1.0], online_hedge_reward_scale=100.0),
    )
    assert result.metadata.uses_test_for_selection is False
    assert spec["selected_eta"].iloc[0] == 1.0
    assert allocations["tabular_mlp_rank_21d"].iloc[0] > allocations["residual_alpha_rank_21d"].iloc[0]


def test_smoothed_champion_selects_alpha_on_validation() -> None:
    valid_dates = pd.date_range("2020-01-01", periods=8, freq="B")
    test_dates = pd.date_range("2020-02-01", periods=8, freq="B")
    valid_returns = pd.DataFrame({"date": valid_dates, "tabular_mlp_rank_21d": [0.01] * len(valid_dates)})
    valid_frame = pd.DataFrame(
        [
            {"date": date, "symbol": symbol, "next_return_1d": 0.01 if symbol == "AAA" else 0.0}
            for date in valid_dates
            for symbol in ["AAA", "BBB"]
        ]
    )
    test_frame = pd.DataFrame(
        [
            {"date": date, "symbol": symbol, "next_return_1d": 0.01 if symbol == "AAA" else 0.0}
            for date in test_dates
            for symbol in ["AAA", "BBB"]
        ]
    )
    all_weights = {"tabular_mlp_rank_21d": pd.concat([_weights(valid_dates, "AAA"), _weights(test_dates, "AAA")], ignore_index=True)}
    result, spec = run_smoothed_champion_validated(
        valid_returns,
        returns_wide(valid_frame),
        all_weights,
        returns_wide(test_frame),
        default_registry().require("controller_mas_smoothed_champion_validated"),
        PortfolioConfig(top_k=1, max_weight=1.0, transaction_cost_bps=0.0),
        ControllerConfig(champion_smoothing_grid=[0.0, 0.4]),
    )
    assert result.metadata.uses_test_for_selection is False
    assert set(spec["smoothing_alpha"]) == {0.0, 0.4}
    assert result.metrics["total_return"] > 0.0
