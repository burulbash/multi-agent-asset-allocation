from __future__ import annotations

import pandas as pd

from mas_stock_agents.ml.agents.graph_temporal import rolling_corr_graph_scores


def test_corr_graph_scores_do_not_require_future_returns(sample_feature_frame) -> None:
    frame, _, symbols = sample_feature_frame
    ret = frame.pivot(index="date", columns="symbol", values="next_return_1d").reset_index()
    scores_a = rolling_corr_graph_scores(frame, ret, lookback=5)
    ret_future_changed = ret.copy()
    last = ret_future_changed.index[-1]
    ret_future_changed.loc[last, symbols] = 99.0
    scores_b = rolling_corr_graph_scores(frame.iloc[: -len(symbols)], ret_future_changed, lookback=5)
    common_date = pd.to_datetime(frame["date"]).sort_values().unique()[-3]
    a = scores_a[pd.to_datetime(scores_a["date"]) == common_date]["score"].reset_index(drop=True)
    b = scores_b[pd.to_datetime(scores_b["date"]) == common_date]["score"].reset_index(drop=True)
    assert a.equals(b)
