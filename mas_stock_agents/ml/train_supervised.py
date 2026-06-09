from __future__ import annotations

import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from torch import nn
from torch.utils.data import DataLoader

from mas_stock_agents.portfolio.metrics import compute_metrics
from mas_stock_agents.portfolio.panel import load_panel_from_csv

from .datasets import (
    CommitteeDataset,
    CommitteeFeatureScaler,
    GraphTemporalDataset,
    StandardScaler3D,
    TemporalAssetDataset,
    build_committee_learning_arrays,
    build_default_feature_bundle,
    date_to_index,
)
from .losses import committee_loss, direction_loss, ranking_loss, regression_loss
from .models_ensemble import CommitteeAttentionMoE, CommitteeMLP
from .models_graph import GraphTemporalPredictor
from .models_temporal import LSTMForecaster, TransformerForecaster
from .reporting import (
    save_history_plot,
    save_portfolio_curve_plot,
    save_pred_target_plot,
    save_summary_row,
)


@dataclass
class EarlyStopper:
    patience: int = 10
    best_value: float | None = None
    bad_epochs: int = 0

    def step(self, value: float) -> bool:
        if self.best_value is None or value < self.best_value - 1e-10:
            self.best_value = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def load_ml_config(path: str | Path) -> Dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError("ML config must be a mapping")
    return cfg


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device_from_cfg(cfg: Dict[str, Any]) -> torch.device:
    dev = str(cfg.get("training", {}).get("device", "cpu"))
    return torch.device("cuda" if dev == "cuda" and torch.cuda.is_available() else "cpu")


def _make_run_dir(cfg: Dict[str, Any]) -> Path:
    from datetime import datetime, timezone

    base = Path(cfg.get("outputs", {}).get("out_dir", "outputs/ml_runs"))
    base.mkdir(parents=True, exist_ok=True)
    run = base / f"ml_run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run.mkdir(parents=True, exist_ok=True)
    return run


class SklearnWrapper:
    def __init__(self, model: Any, task: str) -> None:
        self.model = model
        self.task = task

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.task == "direction" and hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1:2]
        return self.model.predict(X).reshape(-1, 1)


def _build_temporal_model(cfg: Dict[str, Any], input_dim: int) -> nn.Module:
    mc = cfg.get("model", {})
    name = str(mc.get("name", "lstm")).lower()
    if name in {"lstm", "ml_lstm"}:
        return LSTMForecaster(
            input_dim=input_dim,
            hidden_dim=int(mc.get("hidden_dim", 64)),
            num_layers=int(mc.get("num_layers", 2)),
            dropout=float(mc.get("dropout", 0.1)),
        )
    return TransformerForecaster(
        input_dim=input_dim,
        d_model=int(mc.get("d_model", 96)),
        nhead=int(mc.get("nhead", 4)),
        num_layers=int(mc.get("num_layers", 2)),
        ff_dim=int(mc.get("ff_dim", 192)),
        dropout=float(mc.get("dropout", 0.1)),
        pooling=str(mc.get("pooling", "attention")),
    )


def _build_graph_model(cfg: Dict[str, Any], input_dim: int) -> nn.Module:
    mc = cfg.get("model", {})
    return GraphTemporalPredictor(
        input_dim=input_dim,
        hidden_dim=int(mc.get("hidden_dim", 64)),
        num_layers=int(mc.get("num_layers", 1)),
        dropout=float(mc.get("dropout", 0.1)),
    )


def _build_committee_model(cfg: Dict[str, Any], market_dim: int, expert_dim: int, n_experts: int) -> nn.Module:
    mc = cfg.get("model", {})
    name = str(mc.get("name", "ml_committee_mlp")).lower()
    if name in {"committee_mlp", "mlp", "meta_mlp", "ml_committee_mlp", "supervised_committee_mlp"}:
        return CommitteeMLP(
            market_dim,
            expert_dim,
            n_experts,
            hidden_dim=int(mc.get("hidden_dim", 128)),
            dropout=float(mc.get("dropout", 0.1)),
        )
    return CommitteeAttentionMoE(
        market_dim,
        expert_dim,
        n_experts,
        d_model=int(mc.get("d_model", 96)),
        n_heads=int(mc.get("n_heads", 4)),
        dropout=float(mc.get("dropout", 0.1)),
    )


def _build_sklearn_model(cfg: Dict[str, Any], task: str) -> SklearnWrapper:
    name = str(cfg.get("model", {}).get("name", "hist_gb")).lower()
    if name in {"hist_gb", "sklearn_hist_gb", "hist_gradient_boosting"}:
        model = (
            HistGradientBoostingClassifier(max_depth=int(cfg.get("model", {}).get("max_depth", 6)))
            if task == "direction"
            else HistGradientBoostingRegressor(max_depth=int(cfg.get("model", {}).get("max_depth", 6)))
        )
    else:
        model = (
            RandomForestClassifier(
                n_estimators=int(cfg.get("model", {}).get("n_estimators", 300)),
                random_state=int(cfg.get("seed", 42)),
            )
            if task == "direction"
            else RandomForestRegressor(
                n_estimators=int(cfg.get("model", {}).get("n_estimators", 300)),
                random_state=int(cfg.get("seed", 42)),
            )
        )
    return SklearnWrapper(model, task)


def _flatten_loader(loader: DataLoader, target_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    ds: List[np.ndarray] = []
    ss: List[np.ndarray] = []
    for b in loader:
        xs.append(b["x"].numpy().reshape(len(b["x"]), -1))
        ys.append(b[target_name].numpy())
        ds.append(b["date_idx"].numpy())
        ss.append(b["symbol_idx"].numpy())
    return np.vstack(xs), np.vstack(ys), np.concatenate(ds), np.concatenate(ss)


def _compute_pred_metrics(task: str, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    out = {
        "rmse": float(np.sqrt(np.mean((pred - target) ** 2))),
        "mae": float(np.mean(np.abs(pred - target))),
    }
    if task == "direction":
        prob = 1.0 / (1.0 + np.exp(-pred)) if np.any((pred < 0) | (pred > 1)) else np.clip(pred, 0.0, 1.0)
        out["accuracy"] = float(((prob >= 0.5) == (target >= 0.5)).mean())
    elif task == "regression":
        out["sign_accuracy"] = float(((pred >= 0.0) == (target >= 0.0)).mean())
    corr = np.corrcoef(pred, target)[0, 1] if len(pred) > 2 and np.std(pred) > 1e-8 and np.std(target) > 1e-8 else 0.0
    out["corr"] = float(np.nan_to_num(corr, nan=0.0))
    return out


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=axis, keepdims=True), 1e-12, None)


def _resolve_temporal_splits(bundle_dates: pd.DatetimeIndex, sp: Dict[str, Any]) -> Dict[str, List[int]]:
    train_start_i = date_to_index(bundle_dates, sp["train_start"], side="left")
    train_end_i = date_to_index(bundle_dates, sp["train_end"], side="right")
    train_idx = list(range(train_start_i, train_end_i))

    if sp.get("valid_start"):
        valid_start_i = date_to_index(bundle_dates, sp["valid_start"], side="left")
    else:
        valid_start_i = train_end_i
    if sp.get("valid_end"):
        valid_end_i = date_to_index(bundle_dates, sp["valid_end"], side="right")
    else:
        valid_end_i = valid_start_i
    valid_idx = list(range(valid_start_i, valid_end_i))

    if not valid_idx:
        cut = max(10, int(0.15 * len(train_idx)))
        valid_idx = train_idx[-cut:]
        train_idx = train_idx[:-cut]

    if sp.get("test_start"):
        test_start_i = date_to_index(bundle_dates, sp["test_start"], side="left")
    elif sp.get("eval_start"):
        test_start_i = date_to_index(bundle_dates, sp["eval_start"], side="left")
    else:
        test_start_i = valid_end_i
    if sp.get("test_end"):
        test_end_i = date_to_index(bundle_dates, sp["test_end"], side="right")
    elif sp.get("eval_end"):
        test_end_i = date_to_index(bundle_dates, sp["eval_end"], side="right")
    else:
        test_end_i = len(bundle_dates) - 1
    test_idx = list(range(test_start_i, test_end_i))
    return {"train": train_idx, "valid": valid_idx, "test": test_idx}


def _preprocessing_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    pcfg = cfg.get("preprocessing", {})
    return {
        "scaler": str(pcfg.get("scaler", "robust")),
        "clip_value": None if pcfg.get("clip_value") is None else float(pcfg.get("clip_value", 5.0)),
    }


def _torch_train_loop(model: nn.Module, train_loader: DataLoader, valid_loader: DataLoader, cfg: Dict[str, Any], task: str, device: torch.device, mode: str, run_dir: Path) -> Dict[str, Any]:
    model.to(device)
    tc = cfg.get("training", {})
    opt = torch.optim.AdamW(model.parameters(), lr=float(tc.get("lr", 1e-3)), weight_decay=float(tc.get("weight_decay", 1e-5)))
    stopper = EarlyStopper(patience=int(tc.get("early_stopping_patience", 8)))
    history: List[Dict[str, float]] = []
    best_path = run_dir / "checkpoints" / "best_model.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)

    def loss_fn(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if mode == "committee":
            logits = model(batch["market_x"].to(device), batch["expert_x"].to(device))
            return committee_loss(logits, batch["target_u"].to(device), batch["target_best"].to(device))
        pred = model(batch["x"].to(device), batch["adj"].to(device)) if mode == "graph" else model(batch["x"].to(device))
        if task == "regression":
            return regression_loss(pred, batch["y_reg"].to(device))
        if task == "direction":
            return direction_loss(pred, batch["y_dir"].to(device))
        return ranking_loss(pred, batch["y_rank"].to(device))

    for ep in range(1, int(tc.get("epochs", 20)) + 1):
        model.train()
        tr: List[float] = []
        for b in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr.append(float(loss.item()))
        model.eval()
        va: List[float] = []
        with torch.no_grad():
            for b in valid_loader:
                va.append(float(loss_fn(b).item()))
        row = {"epoch": ep, "train_loss": float(np.mean(tr)) if tr else 0.0, "valid_loss": float(np.mean(va)) if va else 0.0}
        history.append(row)
        if row["valid_loss"] <= (stopper.best_value if stopper.best_value is not None else float("inf")):
            torch.save(model.state_dict(), best_path)
        if stopper.step(row["valid_loss"]):
            break
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
    return {"checkpoint": str(best_path), "history": history}


def _predict_torch(model: nn.Module, loader: DataLoader, device: torch.device, mode: str, task: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for b in loader:
            if mode == "committee":
                pred = model(b["market_x"].to(device), b["expert_x"].to(device)).cpu().numpy()
                tgt = b["target_u"].numpy()
                tgt_raw = b.get("target_u_raw")
                tgt_ret = b.get("target_return_raw")
                tgt_raw = tgt_raw.numpy() if tgt_raw is not None else None
                tgt_ret = tgt_ret.numpy() if tgt_ret is not None else None
                best = b["target_best"].numpy()
                probs = _softmax_np(pred, axis=1)
                for i in range(len(pred)):
                    row: Dict[str, Any] = {"sample": len(rows), "target_best": int(best[i]), "pred_best": int(np.argmax(pred[i]))}
                    for j in range(pred.shape[1]):
                        row[f"pred_logit_{j}"] = float(pred[i, j])
                        row[f"pred_prob_{j}"] = float(probs[i, j])
                        row[f"target_u_{j}"] = float(tgt[i, j])
                        if tgt_raw is not None:
                            row[f"target_raw_u_{j}"] = float(tgt_raw[i, j])
                        if tgt_ret is not None:
                            row[f"target_return_{j}"] = float(tgt_ret[i, j])
                    rows.append(row)
                continue
            pred = model(b["x"].to(device), b["adj"].to(device)).cpu().numpy() if mode == "graph" else model(b["x"].to(device)).cpu().numpy()
            if mode == "graph":
                for i in range(len(pred)):
                    t = int(b["date_idx"][i].item())
                    for j in range(pred.shape[1]):
                        target = b["y_reg"][i, j, 0] if task == "regression" else b["y_dir"][i, j, 0] if task == "direction" else b["y_rank"][i, j, 0]
                        rows.append({"date_idx": t, "symbol_slot": j, "prediction": float(pred[i, j, 0]), "target": float(target.item())})
            else:
                for i in range(len(pred)):
                    target = b["y_reg"][i, 0] if task == "regression" else b["y_dir"][i, 0] if task == "direction" else b["y_rank"][i, 0]
                    rows.append({"date_idx": int(b["date_idx"][i].item()), "symbol_idx": int(b["symbol_idx"][i].item()), "prediction": float(pred[i, 0]), "target": float(target.item())})
    return pd.DataFrame(rows)


def _lookup_real_future_return(bundle: Any, date_idx: int, symbol: str) -> float:
    try:
        s_idx = bundle.symbols.index(symbol)
    except ValueError:
        return 0.0
    return float(bundle.target_return[int(date_idx), int(s_idx)])


def _enrich_temporal_prediction_frame(pred_df: pd.DataFrame, bundle: Any, task: str) -> pd.DataFrame:
    if pred_df.empty:
        return pred_df
    pred_df = pred_df.copy()
    pred_df["date"] = pred_df["date_idx"].map(lambda i: bundle.dates[int(i)].strftime("%Y-%m-%d"))
    if "symbol_idx" in pred_df.columns:
        pred_df["symbol"] = pred_df["symbol_idx"].map(lambda i: bundle.symbols[int(i)])
    elif "symbol_slot" in pred_df.columns:
        pred_df["symbol"] = pred_df["symbol_slot"].map(lambda i: bundle.symbols[int(i)])
    pred_df["future_return_real"] = [
        _lookup_real_future_return(bundle, int(di), str(sym)) for di, sym in zip(pred_df["date_idx"], pred_df["symbol"])
    ]
    pred_df["target_train"] = pred_df["target"].astype(float)
    if task == "ranking":
        pred_df["target"] = pred_df["target_train"]
        pred_df["target_rank"] = pred_df["target_train"]
    elif task == "direction":
        pred_df["target_direction"] = pred_df["target_train"]
    else:
        pred_df["target_return"] = pred_df["target_train"]
    return pred_df


def _compute_cross_section_metrics(pred_df: pd.DataFrame, top_k: int = 5) -> Dict[str, float]:
    required = {"date", "symbol", "prediction"}
    if pred_df.empty or not required.issubset(pred_df.columns):
        return {}
    realized_col = "future_return_real" if "future_return_real" in pred_df.columns else "target"
    if realized_col not in pred_df.columns:
        return {}
    rank_ic: List[float] = []
    topk_ret: List[float] = []
    top1_ret: List[float] = []
    top1_hit: List[float] = []
    ndcg_vals: List[float] = []
    for _, g in pred_df.groupby("date"):
        if len(g) < 3:
            continue
        p = g["prediction"].to_numpy(dtype=float)
        y_real = g[realized_col].to_numpy(dtype=float)
        if np.std(p) > 1e-8 and np.std(y_real) > 1e-8:
            p_rank = pd.Series(p).rank(method="average").to_numpy(dtype=float)
            y_rank = pd.Series(y_real).rank(method="average").to_numpy(dtype=float)
            corr = np.corrcoef(p_rank, y_rank)[0, 1]
            rank_ic.append(float(np.nan_to_num(corr, nan=0.0)))
        order = np.argsort(p)[::-1]
        k = max(1, min(top_k, len(order)))
        topk_ret.append(float(y_real[order[:k]].mean()))
        top1_ret.append(float(y_real[order[0]]))
        top1_hit.append(float(int(order[0] == np.argmax(y_real))))
        gains = np.maximum(y_real[order], 0.0)
        discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
        dcg = float(np.sum(gains * discounts))
        ideal = np.sort(np.maximum(y_real, 0.0))[::-1]
        idcg = float(np.sum(ideal * discounts))
        ndcg_vals.append(dcg / idcg if idcg > 1e-12 else 0.0)
    out: Dict[str, float] = {}
    if rank_ic:
        out["rank_ic_mean"] = float(np.mean(rank_ic))
        out["rank_ic_median"] = float(np.median(rank_ic))
    if topk_ret:
        out["topk_realized_future_return_mean"] = float(np.mean(topk_ret))
    if top1_ret:
        out["top1_realized_future_return_mean"] = float(np.mean(top1_ret))
    if top1_hit:
        out["top1_selection_accuracy"] = float(np.mean(top1_hit))
    if ndcg_vals:
        out["ndcg_mean"] = float(np.mean(ndcg_vals))
    return out


def _add_temporal_portfolio_metrics(pred_df: pd.DataFrame, bundle: Any, cfg: Dict[str, Any], metrics: Dict[str, Any], run_dir: Path) -> None:
    if len(pred_df) == 0 or not {"date", "symbol", "date_idx"}.issubset(pred_df.columns):
        return
    realized_col = "future_return_real" if "future_return_real" in pred_df.columns else None
    if realized_col is None:
        return

    ecfg = cfg.get("evaluation", {})
    top_k = int(ecfg.get("top_k", 5))
    max_weight = float(ecfg.get("max_weight", 0.25))
    cost_bps = float(ecfg.get("cost_bps", 10.0))
    allocation_method = str(ecfg.get("allocation_method", "topk_softmax")).lower()
    temperature = float(ecfg.get("temperature", 0.35))
    score_clip = float(ecfg.get("score_clip", 5.0))
    positive_threshold = float(ecfg.get("positive_threshold", 0.0))
    confidence_power = float(ecfg.get("confidence_power", 1.0))
    volatility_aware = bool(ecfg.get("volatility_aware", True))

    vol_idx = None
    if hasattr(bundle, "feature_names") and "vol_20" in bundle.feature_names:
        vol_idx = bundle.feature_names.index("vol_20")

    prev = np.zeros(len(bundle.symbols))
    eq: List[float] = []
    rets: List[float] = []
    to: List[float] = []
    cost: List[float] = []
    weights: List[np.ndarray] = []
    date_labels: List[str] = []

    grouped = pred_df.sort_values(["date_idx", "symbol"]).groupby("date", sort=False)
    for date_label, g in grouped:
        scores_series = g.set_index("symbol")["prediction"].reindex(bundle.symbols).fillna(-1e9)
        realized_series = g.set_index("symbol")[realized_col].reindex(bundle.symbols).fillna(0.0)
        scores = np.clip(scores_series.to_numpy(dtype=float), -score_clip, score_clip)
        date_idx = int(g["date_idx"].iloc[0])
        if volatility_aware and vol_idx is not None:
            vol = np.clip(bundle.features[date_idx, :, vol_idx].astype(float), 1e-4, None)
        else:
            vol = np.ones(len(scores), dtype=float)

        rank_order = np.argsort(scores)[::-1]
        k = max(1, min(top_k, len(rank_order)))
        idx = rank_order[:k]
        w = np.zeros(len(scores), dtype=float)
        if allocation_method == "topk_equal":
            w[idx] = 1.0 / len(idx)
        else:
            strength = scores[idx] / vol[idx]
            if allocation_method == "positive_softmax":
                pos = np.maximum(strength - positive_threshold, 0.0)
                if pos.sum() > 1e-10:
                    strength = np.log1p(pos)
            strength = np.sign(strength) * (np.abs(strength) ** confidence_power)
            probs = _softmax_np(strength / max(temperature, 1e-4))
            w[idx] = probs

        w = np.minimum(w, max_weight)
        w = w / max(w.sum(), 1e-12)
        turnover = float(np.abs(w - prev).sum())
        c = cost_bps / 10000.0 * turnover
        realized_next_ret = float(np.dot(w, realized_series.to_numpy(dtype=float)))
        r = realized_next_ret - c

        rets.append(r)
        to.append(turnover)
        cost.append(c)
        eq.append((eq[-1] if eq else 1.0) * (1.0 + r))
        weights.append(w)
        date_labels.append(str(date_label))
        prev = w

    dates = pd.DatetimeIndex(pd.to_datetime(date_labels))
    pm = compute_metrics(dates=dates, equity=np.asarray(eq), net_ret=np.asarray(rets), turnover=np.asarray(to), cost=np.asarray(cost))
    metrics.update({f"portfolio_{k}": v for k, v in pm.items()})
    pd.DataFrame(weights, columns=bundle.symbols).assign(date=dates.strftime("%Y-%m-%d")).to_csv(run_dir / "portfolio_from_predictions_weights.csv", index=False)
    curve_path = run_dir / "portfolio_from_predictions_curve.csv"
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "equity": eq, "ret": rets, "turnover": to, "cost": cost}).to_csv(curve_path, index=False)
    save_portfolio_curve_plot(curve_path, run_dir / "portfolio_from_predictions_nav.png")


def _compute_committee_metrics(pred_df: pd.DataFrame) -> Dict[str, Any]:
    pred_cols = [c for c in pred_df.columns if c.startswith("pred_logit_") or c.startswith("pred_logit__")]
    if not pred_cols:
        pred_cols = [c for c in pred_df.columns if c.startswith("pred_prob_") or c.startswith("pred_prob__")]
    pred_labels = pred_df[pred_cols].to_numpy().argmax(axis=1)
    true_labels = pred_df["target_best"].to_numpy()
    metrics: Dict[str, Any] = {
        "accuracy": float((pred_labels == true_labels).mean()),
        "n_predictions": int(len(pred_df)),
        "run_mode": "committee",
        "task": "committee_selection",
        "committee_line": "supervised_ml_committee",
    }
    prob_cols = [c for c in pred_df.columns if c.startswith("pred_prob_") or c.startswith("pred_prob__")]
    utility_cols = [c for c in pred_df.columns if c.startswith("target_u_") or c.startswith("target_u__")]
    raw_utility_cols = [c for c in pred_df.columns if c.startswith("target_raw_u_") or c.startswith("target_raw_u__")]
    raw_return_cols = [c for c in pred_df.columns if c.startswith("target_return_") or c.startswith("target_return__")]
    if utility_cols:
        U = pred_df[utility_cols].to_numpy(dtype=float)
        selected_u = U[np.arange(len(U)), pred_labels]
        oracle_u = U.max(axis=1)
        metrics["selected_utility_mean"] = float(selected_u.mean())
        metrics["oracle_utility_mean"] = float(oracle_u.mean())
        metrics["utility_regret_mean"] = float((oracle_u - selected_u).mean())
    if raw_utility_cols:
        U_raw = pred_df[raw_utility_cols].to_numpy(dtype=float)
        selected_raw = U_raw[np.arange(len(U_raw)), pred_labels]
        oracle_raw = U_raw.max(axis=1)
        metrics["selected_raw_utility_mean"] = float(selected_raw.mean())
        metrics["oracle_raw_utility_mean"] = float(oracle_raw.mean())
        metrics["raw_utility_regret_mean"] = float((oracle_raw - selected_raw).mean())
    if raw_return_cols:
        R_raw = pred_df[raw_return_cols].to_numpy(dtype=float)
        selected_ret = R_raw[np.arange(len(R_raw)), pred_labels]
        oracle_ret = R_raw.max(axis=1)
        metrics["selected_realized_expert_return_mean"] = float(selected_ret.mean())
        metrics["oracle_realized_expert_return_mean"] = float(oracle_ret.mean())
        metrics["realized_expert_return_regret_mean"] = float((oracle_ret - selected_ret).mean())
    if prob_cols:
        metrics["mean_confidence"] = float(pred_df[prob_cols].max(axis=1).mean())
    return metrics


def _rename_committee_prediction_columns(pred_df: pd.DataFrame, expert_names: List[str]) -> pd.DataFrame:
    rename: Dict[str, str] = {}
    for j, name in enumerate(expert_names):
        safe = str(name)
        rename[f"pred_logit_{j}"] = f"pred_logit__{safe}"
        rename[f"pred_prob_{j}"] = f"pred_prob__{safe}"
        rename[f"target_u_{j}"] = f"target_u__{safe}"
    return pred_df.rename(columns=rename)


def train_supervised(config_path: str | Path) -> Path:
    cfg = load_ml_config(config_path)
    _seed_everything(int(cfg.get("seed", 42)))
    torch.set_num_threads(int(cfg.get("training", {}).get("num_threads", 1)))
    run_dir = _make_run_dir(cfg)
    (run_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    panel = load_panel_from_csv(cfg["data"]["csv_path"])
    bond_symbols = cfg.get("data", {}).get("bond_symbols", ["TLT", "IEF", "SHY", "LQD", "HYG"])
    mode = str(cfg.get("dataset", {}).get("kind", "temporal_panel")).lower()
    task = str(cfg.get("task", {}).get("name", "regression")).lower()
    device = _device_from_cfg(cfg)
    preproc = _preprocessing_cfg(cfg)

    if mode in {"temporal_panel", "graph_temporal"}:
        bundle = build_default_feature_bundle(panel, bond_symbols=bond_symbols)
        seq_len = int(cfg.get("dataset", {}).get("seq_len", 30))
        split_idx = _resolve_temporal_splits(bundle.dates, cfg["splits"])
        scaler = StandardScaler3D.fit(bundle.features[np.array(split_idx["train"])], method=preproc["scaler"], clip_value=preproc["clip_value"])
        if mode == "graph_temporal":
            tr = GraphTemporalDataset(bundle, split_idx["train"], seq_len, scaler)
            va = GraphTemporalDataset(bundle, split_idx["valid"], seq_len, scaler)
            te = GraphTemporalDataset(bundle, split_idx["test"], seq_len, scaler)
            bs = int(cfg.get("training", {}).get("batch_size", 16))
            trl = DataLoader(tr, batch_size=min(bs, max(1, len(tr))), shuffle=True)
            val = DataLoader(va, batch_size=min(bs, max(1, len(va))), shuffle=False)
            tes = DataLoader(te, batch_size=min(bs, max(1, len(te))), shuffle=False)
            model = _build_graph_model(cfg, input_dim=bundle.features.shape[-1])
            info = _torch_train_loop(model, trl, val, cfg, task, device, "graph", run_dir)
            pred_df = _predict_torch(model, tes, device, "graph", task)
        else:
            tr = TemporalAssetDataset(bundle, split_idx["train"], seq_len, task, scaler)
            va = TemporalAssetDataset(bundle, split_idx["valid"], seq_len, task, scaler)
            te = TemporalAssetDataset(bundle, split_idx["test"], seq_len, task, scaler)
            bs = int(cfg.get("training", {}).get("batch_size", 64))
            trl = DataLoader(tr, batch_size=min(bs, max(1, len(tr))), shuffle=True)
            val = DataLoader(va, batch_size=min(bs, max(1, len(va))), shuffle=False)
            tes = DataLoader(te, batch_size=min(bs, max(1, len(te))), shuffle=False)
            name = str(cfg.get("model", {}).get("name", "lstm")).lower()
            if name.startswith("sklearn") or name in {"hist_gb", "random_forest", "rf"}:
                wrapper = _build_sklearn_model(cfg, task)
                target_name = {"regression": "y_reg", "direction": "y_dir", "ranking": "y_rank"}[task]
                Xtr, ytr, _, _ = _flatten_loader(trl, target_name)
                Xte, yte, dte, ste = _flatten_loader(tes, target_name)
                wrapper.fit(Xtr, ytr.ravel())
                pred = wrapper.predict(Xte)
                pred_df = pd.DataFrame({"date_idx": dte, "symbol_idx": ste, "prediction": pred.ravel(), "target": yte.ravel()})
                (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                ckpt = run_dir / "checkpoints" / "sklearn_model.pkl"
                with ckpt.open("wb") as fh:
                    pickle.dump(wrapper, fh)
                info = {"checkpoint": str(ckpt)}
                pd.DataFrame([{"epoch": 1, "train_loss": float("nan"), "valid_loss": float("nan")}]).to_csv(run_dir / "history.csv", index=False)
            else:
                model = _build_temporal_model(cfg, input_dim=bundle.features.shape[-1])
                info = _torch_train_loop(model, trl, val, cfg, task, device, "temporal", run_dir)
                pred_df = _predict_torch(model, tes, device, "temporal", task)
        pred_df = _enrich_temporal_prediction_frame(pred_df, bundle, task)
        pred_df.to_csv(run_dir / "predictions.csv", index=False)
        metrics = _compute_pred_metrics(task, pred_df["prediction"].to_numpy(), pred_df["target_train"].to_numpy())
        metrics.update(_compute_cross_section_metrics(pred_df, top_k=int(cfg.get("evaluation", {}).get("top_k", 5))))
        metrics.update({"n_predictions": int(len(pred_df)), "run_mode": mode, "task": task, "checkpoint": info.get("checkpoint", "")})
        _add_temporal_portfolio_metrics(pred_df, bundle, cfg, metrics, run_dir)
    elif mode == "committee":
        sp = cfg["splits"]
        expert_names = cfg.get("committee", {}).get("expert_names", ["expert_momentum", "expert_mean_reversion", "expert_low_vol", "expert_bond_tilt"])
        committee_cfg = cfg.get("committee", {})
        common_kwargs = {
            "lookback": int(cfg.get("portfolio_env", {}).get("lookback", 60)),
            "rebalance": str(cfg.get("portfolio_env", {}).get("rebalance", "weekly")),
            "cost_bps": float(cfg.get("portfolio_env", {}).get("cost_bps", 10.0)),
            "expert_names": expert_names,
            "bond_symbols": bond_symbols,
            "max_weight": float(cfg.get("portfolio_env", {}).get("max_weight", 0.25)),
            "seed": int(cfg.get("seed", 42)),
            "trailing_window": int(committee_cfg.get("trailing_window", 20)),
            "risk_aversion": float(committee_cfg.get("risk_aversion", 0.25)),
            "normalize_targets": bool(committee_cfg.get("normalize_targets", True)),
        }
        train_arr = build_committee_learning_arrays(panel, sp["train_start"], sp["train_end"], **common_kwargs)
        if sp.get("valid_end"):
            valid_start = sp.get("valid_start", sp["train_end"])
            valid_arr = build_committee_learning_arrays(panel, valid_start, sp["valid_end"], **common_kwargs)
        else:
            n = len(train_arr["market_x"])
            cut = max(8, int(0.2 * n))
            valid_arr = {k: v[-cut:] if hasattr(v, "__len__") and len(v) == n else v for k, v in train_arr.items()}
            train_arr = {k: v[:-cut] if hasattr(v, "__len__") and len(v) == n else v for k, v in train_arr.items()}
        committee_scaler = CommitteeFeatureScaler.fit(
            train_arr["market_x"],
            train_arr["expert_x"],
            method=preproc["scaler"],
            clip_value=preproc["clip_value"],
        )
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        committee_scaler.save(run_dir / "checkpoints" / "committee_scaler.npz")
        train_market_x, train_expert_x = committee_scaler.transform(train_arr["market_x"], train_arr["expert_x"])
        valid_market_x, valid_expert_x = committee_scaler.transform(valid_arr["market_x"], valid_arr["expert_x"])
        tr = CommitteeDataset(
            train_market_x,
            train_expert_x,
            train_arr["target_u"],
            train_arr["target_best"],
            train_arr.get("target_u_raw"),
            train_arr.get("target_return_raw"),
        )
        va = CommitteeDataset(
            valid_market_x,
            valid_expert_x,
            valid_arr["target_u"],
            valid_arr["target_best"],
            valid_arr.get("target_u_raw"),
            valid_arr.get("target_return_raw"),
        )
        bs = int(cfg.get("training", {}).get("batch_size", 64))
        trl = DataLoader(tr, batch_size=min(bs, max(1, len(tr))), shuffle=True)
        val = DataLoader(va, batch_size=min(bs, max(1, len(va))), shuffle=False)
        model = _build_committee_model(cfg, train_market_x.shape[1], train_expert_x.shape[2], train_expert_x.shape[1])
        info = _torch_train_loop(model, trl, val, cfg, "committee", device, "committee", run_dir)
        pred_df = _predict_torch(model, val, device, "committee", "committee")
        pred_df.insert(0, "date", valid_arr["dates"][: len(pred_df)])
        pred_df = _rename_committee_prediction_columns(pred_df, list(valid_arr["expert_names"]))
        pred_df.to_csv(run_dir / "predictions.csv", index=False)
        metrics = _compute_committee_metrics(pred_df)
        metrics["checkpoint"] = info.get("checkpoint", "")
        pd.DataFrame(train_arr["expert_metrics"]).assign(expert=train_arr["expert_names"]).to_csv(run_dir / "expert_train_metrics.csv", index=False)
        save_pred_target_plot(
            pd.DataFrame({
                "prediction": pred_df[[c for c in pred_df.columns if c.startswith("pred_prob__")]].max(axis=1),
                "target": (pred_df["pred_best"] == pred_df["target_best"]).astype(float),
            }),
            run_dir / "committee_confidence_vs_hit.png",
        )
    else:
        raise KeyError(f"Unknown dataset kind: {mode}")

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    save_summary_row(run_dir, metrics, cfg, split="holdout_test_window", artifact_type="fit_run")
    try:
        save_history_plot(run_dir / "history.csv")
    except (OSError, ValueError, RuntimeError):
        pass
    return run_dir
