from __future__ import annotations

import numpy as np
import pandas as pd

from mas_stock_agents.ml.backtesting.accounting import cap_weights


def returns_wide(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.pivot(index="date", columns="symbol", values="next_return_1d").sort_index().reset_index().fillna(0.0)


def weights_from_scores(frame: pd.DataFrame, scores: np.ndarray, top_k: int, max_weight: float, temperature: float) -> pd.DataFrame:
    tmp = frame[["date", "symbol"]].copy()
    tmp["score"] = np.asarray(scores, dtype=float)
    symbols = sorted(tmp["symbol"].unique().tolist())
    rows: list[dict[str, float | str]] = []
    for date, g in tmp.groupby("date", sort=True):
        g = g.set_index("symbol").reindex(symbols)
        vals = g["score"].fillna(-1e9).to_numpy(dtype=float)
        order = np.argsort(vals)[::-1]
        selected = order[: max(1, min(int(top_k), len(order)))]
        z = vals[selected] / max(float(temperature), 1e-6)
        z = z - np.max(z)
        raw = np.exp(z)
        w_sel = raw / max(float(raw.sum()), 1e-12)
        full = np.zeros(len(symbols), dtype=float)
        full[selected] = w_sel
        full = cap_weights(full, max_weight=max_weight, normalize_to_full_exposure=True)
        rows.append({"date": pd.Timestamp(date).strftime("%Y-%m-%d"), **{s: float(v) for s, v in zip(symbols, full, strict=False)}})
    return pd.DataFrame(rows)


def equal_weight(frame: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    dates = sorted(pd.to_datetime(frame["date"]).unique())
    n = len(symbols)
    return pd.DataFrame([{"date": pd.Timestamp(d).strftime("%Y-%m-%d"), **{s: 1.0 / n for s in symbols}} for d in dates])
