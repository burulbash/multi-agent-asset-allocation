from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.controllers.marl import build_marl_state


def test_marl_state_uses_only_supplied_history() -> None:
    agents = ["a", "b"]
    previous = np.array([0.5, 0.5])
    train_valid = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=3), "a": [0.01, 0.02, 0.03], "b": [0.0, 0.01, 0.0]})
    future_test = pd.DataFrame({"date": [pd.Timestamp("2020-01-04")], "a": [99.0], "b": [99.0]})
    state_without_future = build_marl_state(train_valid, agents, previous)
    state_with_unavailable_future_removed = build_marl_state(pd.concat([train_valid, future_test]).iloc[:-1], agents, previous)
    assert np.allclose(state_without_future, state_with_unavailable_future_removed)
