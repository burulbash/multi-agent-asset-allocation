from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from mas_stock_agents.ml.config import RankingConfig, TrainingConfig
from mas_stock_agents.ml.datasets import DateGroupedDataset, GraphTemporalDateGroupedDataset, TemporalDateGroupedDataset
from mas_stock_agents.ml.losses import (
    listwise_rank_loss,
    masked_direction_loss,
    pairwise_rank_loss,
    portfolio_rank_loss,
    topk_pairwise_rank_loss,
)
from mas_stock_agents.ml.models_ranking import MultiTaskGraphTemporalRanker, MultiTaskTabularRanker, MultiTaskTemporalRanker

LOGGER = logging.getLogger(__name__)


def build_neural_ranker_scores(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    apply_frame: pd.DataFrame,
    feature_cols: list[str],
    symbols: list[str],
    ranking_cfg: RankingConfig,
    training_cfg: TrainingConfig,
    enabled_methods: list[str],
    returns_wide: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    if not ranking_cfg.enabled:
        return {}
    torch.manual_seed(training_cfg.seed)
    scaled_train, scaled_valid, scaled_apply = _scale_frames(train, valid, apply_frame, feature_cols)
    out: dict[str, pd.DataFrame] = {}

    jobs = [
        ("tabular_mlp_rank_21d", "tabular", [21]),
        ("tabular_mlp_rank_multihorizon", "tabular", [1, 5, 21]),
        ("temporal_transformer_rank_21d", "temporal", [21]),
        ("temporal_transformer_rank_multihorizon", "temporal", [1, 5, 21]),
        ("graph_temporal_rank_21d_identity", "graph_identity", [21]),
        ("graph_temporal_rank_21d_corr", "graph_corr", [21]),
    ]
    for name, kind, horizons in jobs:
        if name not in enabled_methods:
            continue
        try:
            LOGGER.info("Training neural ranker %s", name)
            model_cfg = ranking_cfg
            if kind != "tabular" and len(scaled_train["date"].unique()) < ranking_cfg.temporal_lookback:
                model_cfg = replace(ranking_cfg, temporal_lookback=max(5, len(scaled_train["date"].unique()) // 2))
            scores = _train_one_ranker(
                name,
                kind,
                scaled_train,
                scaled_valid,
                scaled_apply,
                feature_cols,
                symbols,
                horizons,
                model_cfg,
                training_cfg.seed,
                returns_wide,
            )
            out[name] = scores
            LOGGER.info("Finished neural ranker %s", name)
        except (RuntimeError, ValueError) as exc:
            LOGGER.warning("Skipping neural ranker %s: %s", name, exc)
    return out


def _scale_frames(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    apply_frame: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    center = train[feature_cols].median()
    scale = train[feature_cols].std(ddof=0).replace(0.0, 1.0).fillna(1.0)

    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out[feature_cols] = ((out[feature_cols] - center) / scale).clip(-8.0, 8.0).fillna(0.0)
        return out

    return transform(train), transform(valid), transform(apply_frame)


def _train_one_ranker(
    name: str,
    kind: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    apply_frame: pd.DataFrame,
    feature_cols: list[str],
    symbols: list[str],
    horizons: list[int],
    cfg: RankingConfig,
    seed: int,
    returns_wide: pd.DataFrame | None,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = _dataset(kind, train, feature_cols, symbols, horizons, cfg, returns_wide)
    valid_dataset = _dataset(kind, valid, feature_cols, symbols, horizons, cfg, returns_wide)
    apply_dataset = _dataset(kind, apply_frame, feature_cols, symbols, horizons, cfg, returns_wide)
    if len(train_dataset) == 0 or len(valid_dataset) == 0:
        raise ValueError("empty ranking dataset")

    if kind == "tabular":
        model: nn.Module = MultiTaskTabularRanker(len(feature_cols), horizons, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    elif kind == "temporal":
        model = MultiTaskTemporalRanker(
            len(feature_cols),
            horizons,
            d_model=cfg.temporal_d_model,
            nhead=4,
            layers=cfg.temporal_layers,
            dropout=cfg.dropout,
        )
    else:
        if returns_wide is None:
            raise ValueError("graph ranker requires returns_wide")
        model = MultiTaskGraphTemporalRanker(
            len(feature_cols),
            horizons,
            d_model=cfg.temporal_d_model,
            nhead=4,
            layers=cfg.temporal_layers,
            dropout=cfg.dropout,
        )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_dataset, batch_size=cfg.batch_size_dates, shuffle=True, generator=rng)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_score = -np.inf
    for _ in range(max(1, cfg.epochs)):
        model.train()
        for batch in loader:
            x = batch["x"].to(device)
            mask = batch["mask"].to(device)
            if kind.startswith("graph"):
                pred = model(x, batch["adj"].to(device))
            else:
                pred = model(x)
            loss = _ranker_loss(pred, batch, horizons, mask, cfg, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        valid_score = _validation_rank_ic(model, valid_dataset, horizons, cfg, device, kind)
        if valid_score > best_score:
            best_score = valid_score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return _predict_scores(model, apply_dataset, symbols, horizons, cfg, device, kind)


def _dataset(
    kind: str,
    frame: pd.DataFrame,
    feature_cols: list[str],
    symbols: list[str],
    horizons: list[int],
    cfg: RankingConfig,
    returns_wide: pd.DataFrame | None = None,
) -> DateGroupedDataset:
    if kind == "tabular":
        return DateGroupedDataset(frame, feature_cols, symbols, horizons)
    if kind == "temporal":
        return TemporalDateGroupedDataset(frame, feature_cols, symbols, horizons, lookback=cfg.temporal_lookback)
    if returns_wide is None:
        raise ValueError("graph dataset requires returns_wide")
    mode = "identity" if kind == "graph_identity" else "corr"
    return GraphTemporalDateGroupedDataset(
        frame,
        feature_cols,
        symbols,
        horizons,
        lookback=cfg.temporal_lookback,
        returns_wide=returns_wide,
        adjacency_window=cfg.graph_adjacency_window,
        adjacency_mode=mode,
    )


def _ranker_loss(
    pred: dict[str, dict[str, torch.Tensor]],
    batch: dict[str, torch.Tensor],
    horizons: list[int],
    mask: torch.Tensor,
    cfg: RankingConfig,
    device: torch.device,
) -> torch.Tensor:
    losses = []
    for horizon in horizons:
        score = pred["scores"][str(horizon)]
        direction = pred["directions"][str(horizon)]
        target = batch[f"y_{horizon}d"].to(device)
        losses.append(cfg.pairwise_weight * pairwise_rank_loss(score, target, mask))
        losses.append(cfg.listwise_weight * listwise_rank_loss(score, target, mask))
        losses.append(cfg.topk_pairwise_weight * topk_pairwise_rank_loss(score, target, mask, k=cfg.topk_loss_k))
        losses.append(
            cfg.portfolio_weight
            * portfolio_rank_loss(
                score,
                target,
                mask,
                temperature=cfg.portfolio_temperature,
                concentration_penalty=cfg.portfolio_concentration_penalty,
                downside_penalty=cfg.portfolio_downside_penalty,
            )
        )
        losses.append(cfg.direction_weight * masked_direction_loss(direction, target, mask))
    return torch.stack(losses).mean()


def _validation_rank_ic(
    model: nn.Module,
    dataset: DateGroupedDataset,
    horizons: list[int],
    cfg: RankingConfig,
    device: torch.device,
    kind: str,
) -> float:
    scores = _predict_scores(model, dataset, dataset.symbols, horizons, cfg, device, kind)
    truth = dataset.frame[["date", "symbol", "target_return_21d"]]
    truth = truth.assign(date=pd.to_datetime(truth["date"]))
    scores = scores.assign(date=pd.to_datetime(scores["date"]))
    merged = scores.merge(truth, on=["date", "symbol"], how="inner")
    values = []
    for _, group in merged.groupby("date", sort=True):
        if len(group) >= 3:
            corr = group["score"].rank().corr(group["target_return_21d"].rank())
            if pd.notna(corr):
                values.append(float(corr))
    return float(np.mean(values)) if values else -np.inf


def _predict_scores(
    model: nn.Module,
    dataset: DateGroupedDataset,
    symbols: list[str],
    horizons: list[int],
    cfg: RankingConfig,
    device: torch.device,
    kind: str = "tabular",
) -> pd.DataFrame:
    model.eval()
    rows: list[pd.DataFrame] = []
    loader = DataLoader(dataset, batch_size=cfg.batch_size_dates, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            if kind.startswith("graph"):
                pred = model(x, batch["adj"].to(device))["scores"]
            else:
                pred = model(x)["scores"]
            combined = torch.zeros_like(next(iter(pred.values())))
            denom = 0.0
            for horizon in horizons:
                weight = float(cfg.horizon_weights.get(horizon, 1.0))
                combined += weight * pred[str(horizon)]
                denom += weight
            combined = combined / max(denom, 1e-12)
            for i, date in enumerate(batch["date"]):
                local = pd.DataFrame(
                    {"date": pd.Timestamp(date).strftime("%Y-%m-%d"), "symbol": symbols, "score": combined[i].cpu().numpy()}
                )
                rows.append(local)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["date", "symbol", "score"])
