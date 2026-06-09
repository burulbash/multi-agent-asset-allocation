from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mas_stock_agents.ml.config import MethodMetadata


@dataclass(frozen=True)
class BacktestResult:
    nav: pd.DataFrame
    returns: pd.Series
    weights: pd.DataFrame
    metrics: dict[str, float]
    metadata: MethodMetadata


def cap_weights(raw: np.ndarray, max_weight: float, normalize_to_full_exposure: bool = True) -> np.ndarray:
    w = np.maximum(np.asarray(raw, dtype=float), 0.0)
    n = len(w)
    if n == 0:
        return w
    cap = float(max_weight)
    if normalize_to_full_exposure:
        if cap <= 0.0:
            raise ValueError("max_weight must be positive")
        if n * cap < 1.0 - 1e-12:
            raise ValueError(f"Infeasible fully-invested cap: n={n}, max_weight={cap}")
        if float(w.sum()) <= 1e-12:
            return np.ones(n, dtype=float) / n
        active = np.ones(n, dtype=bool)
        out = np.zeros(n, dtype=float)
        remaining = 1.0
        while active.any():
            base = w[active]
            cand = np.ones(active.sum()) * remaining / active.sum() if float(base.sum()) <= 1e-12 else base / float(base.sum()) * remaining
            over = cand > cap + 1e-12
            active_idx = np.flatnonzero(active)
            if not over.any():
                out[active_idx] = cand
                break
            out[active_idx[over]] = cap
            remaining -= float(cap * over.sum())
            active[active_idx[over]] = False
        return out / max(float(out.sum()), 1e-12)
    total = float(w.sum())
    if total > 1.0:
        w = w / total
    return np.minimum(w, cap) if cap > 0 else w


def run_backtest(
    returns_wide: pd.DataFrame,
    weights: pd.DataFrame,
    metadata: MethodMetadata,
    cost_bps: float,
    cash_rate: float = 0.0,
    normalize_to_full_exposure: bool = True,
    max_weight: float = 1.0,
) -> BacktestResult:
    symbols = [c for c in returns_wide.columns if c != "date"]
    ret = returns_wide.copy()
    ret["date"] = pd.to_datetime(ret["date"])
    ret = ret.set_index("date").sort_index()[symbols].fillna(0.0)
    w = weights.copy()
    w["date"] = pd.to_datetime(w["date"])
    w = w.set_index("date").reindex(ret.index).fillna(0.0)
    for symbol in symbols:
        if symbol not in w.columns:
            w[symbol] = 0.0
    w = w[symbols]
    prev = np.zeros(len(symbols), dtype=float)
    nav = 1.0
    rows: list[dict[str, float | str]] = []
    fixed_rows: list[dict[str, float | str]] = []
    for date, row in ret.iterrows():
        cur = cap_weights(w.loc[date].to_numpy(dtype=float), max_weight=max_weight, normalize_to_full_exposure=normalize_to_full_exposure)
        exposure = float(cur.sum())
        cash_weight = max(0.0, 1.0 - exposure)
        turnover = float(np.abs(cur - prev).sum())
        gross = float(np.dot(cur, row.to_numpy(dtype=float)) + cash_weight * float(cash_rate) / 252.0)
        cost = turnover * float(cost_bps) / 10000.0
        net = gross - cost
        nav *= 1.0 + net
        rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "nav": nav,
                "gross_return": gross,
                "net_return": net,
                "turnover": turnover,
                "cost": cost,
                "exposure": exposure,
                "cash_weight": cash_weight,
            }
        )
        fixed_rows.append({"date": date.strftime("%Y-%m-%d"), **{s: float(v) for s, v in zip(symbols, cur, strict=False)}})
        prev = cur
    nav_df = pd.DataFrame(rows)
    metrics = compute_metrics(nav_df)
    return BacktestResult(
        nav=nav_df, returns=nav_df.set_index("date")["net_return"], weights=pd.DataFrame(fixed_rows), metrics=metrics, metadata=metadata
    )


def compute_metrics(nav: pd.DataFrame) -> dict[str, float]:
    if nav.empty:
        return {}
    rets = nav["net_return"].to_numpy(dtype=float)
    eq = nav["nav"].to_numpy(dtype=float)
    n = max(1, len(eq))
    total = float(eq[-1] - 1.0)
    cagr = float(eq[-1] ** (252.0 / n) - 1.0) if eq[-1] > 0 else -1.0
    vol = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if n > 1 else 0.0
    sharpe = float(np.mean(rets) / (np.std(rets, ddof=1) + 1e-12) * np.sqrt(252.0)) if n > 1 else 0.0
    peak = np.maximum.accumulate(eq)
    dd = eq / np.maximum(peak, 1e-12) - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
    return {
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "avg_turnover": float(nav["turnover"].mean()),
        "avg_exposure": float(nav["exposure"].mean()),
        "avg_cash_weight": float(nav["cash_weight"].mean()),
    }


def returns_matrix(results: dict[str, BacktestResult]) -> pd.DataFrame:
    out: pd.DataFrame | None = None
    for name, result in results.items():
        r = result.nav[["date", "net_return"]].rename(columns={"net_return": name})
        out = r if out is None else out.merge(r, on="date", how="inner")
    return pd.DataFrame() if out is None else out
