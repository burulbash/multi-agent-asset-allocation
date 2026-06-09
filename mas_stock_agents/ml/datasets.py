from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DateGroupSample:
    date: pd.Timestamp
    symbols: list[str]
    x: np.ndarray
    y: dict[int, np.ndarray]
    mask: np.ndarray


class DateGroupedDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, feature_cols: list[str], symbols: list[str], horizons: list[int]) -> None:
        self.frame = frame.copy()
        self.frame["date"] = pd.to_datetime(self.frame["date"])
        self.feature_cols = list(feature_cols)
        self.symbols = list(symbols)
        self.horizons = [int(h) for h in horizons]
        self.dates = sorted(self.frame["date"].unique())
        self.by_date = {pd.Timestamp(date): group.set_index("symbol") for date, group in self.frame.groupby("date", sort=True)}

    def __len__(self) -> int:
        return len(self.dates)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        date = pd.Timestamp(self.dates[idx])
        group = self.by_date[date].reindex(self.symbols)
        x = group[self.feature_cols].to_numpy(dtype=np.float32)
        mask = np.isfinite(x).all(axis=1)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        out: dict[str, torch.Tensor | str] = {
            "date": date.strftime("%Y-%m-%d"),
            "x": torch.tensor(x, dtype=torch.float32),
            "mask": torch.tensor(mask, dtype=torch.bool),
        }
        for horizon in self.horizons:
            y = group[f"target_return_{horizon}d"].to_numpy(dtype=np.float32)
            out[f"y_{horizon}d"] = torch.tensor(y, dtype=torch.float32)
        return out


class TemporalDateGroupedDataset(DateGroupedDataset):
    def __init__(self, frame: pd.DataFrame, feature_cols: list[str], symbols: list[str], horizons: list[int], lookback: int) -> None:
        super().__init__(frame, feature_cols, symbols, horizons)
        self.lookback = int(lookback)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        date = pd.Timestamp(self.dates[idx])
        start = max(0, idx - self.lookback + 1)
        seq_dates = [pd.Timestamp(d) for d in self.dates[start : idx + 1]]
        arrays = []
        masks = []
        for item in seq_dates:
            group = self.by_date[item].reindex(self.symbols)
            x = group[self.feature_cols].to_numpy(dtype=np.float32)
            masks.append(np.isfinite(x).all(axis=1))
            arrays.append(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0))
        while len(arrays) < self.lookback:
            arrays.insert(0, np.zeros_like(arrays[0]))
            masks.insert(0, np.zeros_like(masks[0], dtype=bool))
        x_seq = np.stack(arrays, axis=1)
        current = self.by_date[date].reindex(self.symbols)
        mask = masks[-1]
        out: dict[str, torch.Tensor | str] = {
            "date": date.strftime("%Y-%m-%d"),
            "x": torch.tensor(x_seq, dtype=torch.float32),
            "mask": torch.tensor(mask, dtype=torch.bool),
        }
        for horizon in self.horizons:
            out[f"y_{horizon}d"] = torch.tensor(current[f"target_return_{horizon}d"].to_numpy(dtype=np.float32), dtype=torch.float32)
        return out


class GraphTemporalDateGroupedDataset(TemporalDateGroupedDataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        feature_cols: list[str],
        symbols: list[str],
        horizons: list[int],
        lookback: int,
        returns_wide: pd.DataFrame,
        adjacency_window: int,
        adjacency_mode: str,
    ) -> None:
        super().__init__(frame, feature_cols, symbols, horizons, lookback)
        wide = returns_wide.copy()
        wide["date"] = pd.to_datetime(wide["date"])
        self.returns = wide.set_index("date").sort_index().reindex(columns=symbols).fillna(0.0)
        self.adjacency_window = int(adjacency_window)
        self.adjacency_mode = adjacency_mode

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        out = super().__getitem__(idx)
        date = pd.Timestamp(self.dates[idx])
        out["adj"] = torch.tensor(self._adjacency(date), dtype=torch.float32)
        return out

    def _adjacency(self, date: pd.Timestamp) -> np.ndarray:
        n = len(self.symbols)
        if self.adjacency_mode == "identity":
            return np.eye(n, dtype=np.float32)
        hist = self.returns.loc[self.returns.index < date].tail(self.adjacency_window)
        if len(hist) < max(5, self.adjacency_window // 4):
            return np.eye(n, dtype=np.float32)
        corr = hist.corr().fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float32, copy=True)
        np.fill_diagonal(corr, 1.0)
        row_sum = corr.sum(axis=1, keepdims=True)
        return corr / np.maximum(row_sum, 1e-6)


def daily_rank_metrics(scores: pd.DataFrame, truth: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    left = scores.assign(date=pd.to_datetime(scores["date"]))
    right = truth[["date", "symbol", "target_return_21d"]].assign(date=pd.to_datetime(truth["date"]))
    df = left.merge(right, on=["date", "symbol"], how="inner")
    rows: list[dict[str, float | str]] = []
    for date, group in df.groupby("date", sort=True):
        if len(group) < 3:
            continue
        rank_ic = group["score"].rank().corr(group["target_return_21d"].rank(), method="pearson")
        pearson = group["score"].corr(group["target_return_21d"])
        group = group.copy()
        group["ndcg_gain"] = group["target_return_21d"].rank(pct=True)
        top = group.sort_values("score", ascending=False).head(k)
        ideal = group.sort_values("ndcg_gain", ascending=False).head(k)
        discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
        dcg = float(np.sum(top["ndcg_gain"].to_numpy(dtype=float) * discounts))
        idcg = float(np.sum(ideal["ndcg_gain"].to_numpy(dtype=float) * discounts))
        rows.append(
            {
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "rank_ic": float(0.0 if pd.isna(rank_ic) else rank_ic),
                "pearson_ic": float(0.0 if pd.isna(pearson) else pearson),
                "top_k_forward_return": float(top["target_return_21d"].mean()),
                "top_k_hit_rate": float((top["target_return_21d"] > 0.0).mean()),
                "ndcg_at_k": float(dcg / idcg) if abs(idcg) > 1e-12 else 0.0,
            }
        )
    return pd.DataFrame(rows)
