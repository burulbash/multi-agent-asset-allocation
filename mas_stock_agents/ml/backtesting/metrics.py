from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown_curve(nav: pd.DataFrame) -> pd.DataFrame:
    out = nav[["date", "nav"]].copy()
    out["drawdown"] = out["nav"] / out["nav"].cummax().replace(0.0, np.nan) - 1.0
    return out


def yearly_returns(nav: pd.DataFrame) -> pd.DataFrame:
    tmp = nav[["date", "nav"]].copy()
    tmp["date"] = pd.to_datetime(tmp["date"])
    rows = []
    for year, g in tmp.groupby(tmp["date"].dt.year):
        rows.append({"year": int(year), "return": float(g["nav"].iloc[-1] / g["nav"].iloc[0] - 1.0)})
    return pd.DataFrame(rows)


def drawdown_duration(nav: pd.DataFrame) -> int:
    eq = nav["nav"].to_numpy(dtype=float)
    peak = np.maximum.accumulate(eq)
    duration = 0
    best = 0
    for underwater in eq < peak:
        duration = duration + 1 if underwater else 0
        best = max(best, duration)
    return int(best)


def bootstrap_ci(rets: pd.Series, samples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    arr = rets.to_numpy(dtype=float)
    if len(arr) < 5:
        return {"sharpe_low": 0.0, "sharpe_high": 0.0, "mean_return_low": 0.0, "mean_return_high": 0.0}
    sharpe = []
    means = []
    for _ in range(int(samples)):
        b = rng.choice(arr, size=len(arr), replace=True)
        sharpe.append(float(np.mean(b) / (np.std(b, ddof=1) + 1e-12) * np.sqrt(252.0)))
        means.append(float(np.mean(b)))
    return {
        "sharpe_low": float(np.percentile(sharpe, 2.5)),
        "sharpe_high": float(np.percentile(sharpe, 97.5)),
        "mean_return_low": float(np.percentile(means, 2.5)),
        "mean_return_high": float(np.percentile(means, 97.5)),
    }
