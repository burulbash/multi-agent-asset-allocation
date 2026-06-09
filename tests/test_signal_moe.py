from __future__ import annotations

import pandas as pd

from mas_stock_agents.ml.backtesting.portfolio import returns_wide
from mas_stock_agents.ml.config import ControllerConfig, PortfolioConfig
from mas_stock_agents.ml.controllers.signal_moe import run_signal_moe_aggressive_validated, run_signal_moe_validated
from mas_stock_agents.ml.registry import default_registry


def test_signal_moe_searches_on_validation_and_freezes_test() -> None:
    dates = pd.date_range("2020-01-01", periods=12, freq="B")
    symbols = ["AAA", "BBB", "CCC"]
    rows = []
    score_a = []
    score_b = []
    for date in dates:
        for symbol in symbols:
            is_aaa = symbol == "AAA"
            next_return = 0.01 if is_aaa else -0.002
            rows.append({"date": date, "symbol": symbol, "next_return_1d": next_return, "target_return_21d": next_return})
            score_a.append({"date": date, "symbol": symbol, "score": 1.0 if is_aaa else 0.0})
            score_b.append({"date": date, "symbol": symbol, "score": 0.0 if is_aaa else 1.0})
    frame = pd.DataFrame(rows)
    valid = frame[frame["date"] <= dates[5]]
    test = frame[frame["date"] > dates[5]]
    metadata = default_registry().require("signal_moe_gate_validated")
    result, trials, spec, scores = run_signal_moe_validated(
        {"signal_a": pd.DataFrame(score_a), "signal_b": pd.DataFrame(score_b)},
        valid,
        test,
        returns_wide(test),
        metadata,
        PortfolioConfig(top_k=1, max_weight=1.0, transaction_cost_bps=0.0),
        ControllerConfig(signal_moe_trials=6, signal_moe_top_k_grid=[1], signal_moe_temperature_grid=[0.5]),
        seed=7,
    )
    assert result.metadata.uses_test_for_selection is False
    assert result.metrics["total_return"] > 0.0
    assert not trials.empty
    assert spec["search_backend"].iloc[0] == "random_signal_simplex"
    assert set(scores.columns) == {"date", "symbol", "score", "method"}


def test_aggressive_signal_moe_uses_return_seeking_backend() -> None:
    dates = pd.date_range("2020-01-01", periods=12, freq="B")
    symbols = ["AAA", "BBB", "CCC"]
    rows = []
    score_a = []
    score_b = []
    for date in dates:
        for symbol in symbols:
            is_aaa = symbol == "AAA"
            next_return = 0.01 if is_aaa else -0.002
            rows.append({"date": date, "symbol": symbol, "next_return_1d": next_return, "target_return_21d": next_return})
            score_a.append({"date": date, "symbol": symbol, "score": 1.0 if is_aaa else 0.0})
            score_b.append({"date": date, "symbol": symbol, "score": 0.0 if is_aaa else 1.0})
    frame = pd.DataFrame(rows)
    valid = frame[frame["date"] <= dates[5]]
    test = frame[frame["date"] > dates[5]]
    result, _, spec, _ = run_signal_moe_aggressive_validated(
        {"tabular_mlp_rank_21d": pd.DataFrame(score_a), "residual_alpha_rank_21d": pd.DataFrame(score_b)},
        valid,
        test,
        returns_wide(test),
        default_registry().require("controller_signal_moe_aggressive_validated"),
        PortfolioConfig(top_k=1, max_weight=1.0, transaction_cost_bps=0.0),
        ControllerConfig(signal_moe_trials=6, signal_moe_top_k_grid=[1], signal_moe_temperature_grid=[0.5]),
        seed=13,
    )
    assert result.metadata.uses_test_for_selection is False
    assert spec["search_backend"].iloc[0] == "random_signal_simplex_aggressive"
