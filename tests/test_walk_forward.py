from __future__ import annotations

import pandas as pd

from mas_stock_agents.ml.config import ControllerConfig
from mas_stock_agents.ml.controllers.policy_search import search_blend_on_returns


def test_search_blend_uses_supplied_history_only() -> None:
    hist = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=30), "a": 0.01, "b": -0.01})
    agents, weights, trials = search_blend_on_returns(
        hist, ["a", "b"], ControllerConfig(random_search_trials=8, max_blend_agents=2), seed=1
    )
    assert set(agents).issubset({"a", "b"})
    assert len(weights) == len(agents)
    assert not trials.empty
