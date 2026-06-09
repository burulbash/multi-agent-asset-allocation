from __future__ import annotations

import pandas as pd


def blend_horizon_score_columns(scores: pd.DataFrame, weights: dict[int, float] | None = None) -> pd.DataFrame:
    weights = weights or {1: 0.20, 5: 0.35, 21: 0.45}
    out = scores[["date", "symbol"]].copy()
    total = 0.0
    value = 0.0
    for horizon, weight in weights.items():
        col = f"score_{horizon}d"
        if col in scores:
            value = value + float(weight) * scores[col]
            total += float(weight)
    out["score"] = value / max(total, 1e-12)
    return out
