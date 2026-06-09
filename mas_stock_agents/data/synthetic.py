from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_market_panel(
    out_path: str | Path,
    n_days: int = 760,
    seed: int = 42,
    symbols: tuple[str, ...] = ("SPY", "QQQ", "TLT", "GLD", "XLV", "XLE", "IWM", "UUP"),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n_days)
    rows: list[dict[str, object]] = []
    market = rng.normal(0.00035, 0.008, size=n_days)
    style = rng.normal(0.0, 0.006, size=(n_days, len(symbols)))
    for j, sym in enumerate(symbols):
        beta = 0.25 + 0.18 * (j % 4)
        drift = 0.00015 + 0.00005 * (j % 3)
        if sym in {"TLT", "GLD", "UUP"}:
            beta = -0.15 + 0.05 * j
            drift = 0.00010
        ret = drift + beta * market + style[:, j]
        close = 100.0 * np.cumprod(1.0 + ret)
        vol = pd.Series(ret).rolling(20, min_periods=2).std().fillna(float(np.std(ret[:20]))).to_numpy()
        asset_class = "bond" if sym == "TLT" else "commodity" if sym == "GLD" else "currency" if sym == "UUP" else "equity"
        for d, c, r, v in zip(dates, close, ret, vol, strict=False):
            rows.append(
                {
                    "time": d.strftime("%Y-%m-%d"),
                    "date": d.strftime("%Y-%m-%d"),
                    "symbol": sym,
                    "kind": "etf",
                    "asset_class": asset_class,
                    "role": "tradeable",
                    "tradable": True,
                    "close": float(c),
                    "ret": float(r),
                    "vol_est": float(max(v, 1e-6)),
                    "dollar_volume": float(1_000_000 + 10_000 * j),
                }
            )
    df = pd.DataFrame(rows)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df
