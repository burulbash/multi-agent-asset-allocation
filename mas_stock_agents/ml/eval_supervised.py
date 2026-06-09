from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import torch
from torch.utils.data import DataLoader

from mas_stock_agents.portfolio.panel import load_panel_from_csv

from .datasets import (
    CommitteeDataset,
    CommitteeFeatureScaler,
    GraphTemporalDataset,
    StandardScaler3D,
    TemporalAssetDataset,
    build_committee_learning_arrays,
    build_default_feature_bundle,
)
from .reporting import save_portfolio_curve_plot, save_pred_target_plot, save_summary_row
from .train_supervised import (
    _add_temporal_portfolio_metrics,
    _build_committee_model,
    _build_graph_model,
    _build_temporal_model,
    _compute_committee_metrics,
    _compute_cross_section_metrics,
    _enrich_temporal_prediction_frame,
    _compute_pred_metrics,
    _device_from_cfg,
    _predict_torch,
    _preprocessing_cfg,
    _rename_committee_prediction_columns,
    _resolve_temporal_splits,
    load_ml_config,
)


def _make_eval_dir(cfg: Dict[str, Any], predictions_path: str | Path | None) -> Path:
    if predictions_path:
        run_dir = Path(predictions_path).parent
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    base = Path(cfg.get("outputs", {}).get("eval_out_dir", "outputs/ml_eval"))
    base.mkdir(parents=True, exist_ok=True)
    run_dir = base / f"eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def eval_supervised(config_path: str | Path, checkpoint_path: str | Path | None = None, predictions_path: str | Path | None = None) -> Path:
    cfg = load_ml_config(config_path)
    torch.set_num_threads(int(cfg.get("training", {}).get("num_threads", 1)))
    run_dir = _make_eval_dir(cfg, predictions_path)
    panel = load_panel_from_csv(cfg["data"]["csv_path"])
    bond_symbols = cfg.get("data", {}).get("bond_symbols", ["TLT", "IEF", "SHY", "LQD", "HYG"])
    mode = str(cfg.get("dataset", {}).get("kind", "temporal_panel")).lower()
    task = str(cfg.get("task", {}).get("name", "regression")).lower()
    seq_len = int(cfg.get("dataset", {}).get("seq_len", 30))
    device = _device_from_cfg(cfg)
    preproc = _preprocessing_cfg(cfg)
    checkpoint_value = str(checkpoint_path or cfg.get("evaluation", {}).get("checkpoint", ""))

    if mode == "committee":
        sp = cfg["splits"]
        eval_start = sp.get("eval_start", sp.get("valid_start", sp.get("train_end")))
        eval_end = sp.get("eval_end", sp.get("test_end", sp.get("valid_end", sp.get("train_end"))))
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
        scaler_path = None
        if checkpoint_path is not None:
            candidate = Path(checkpoint_path).parent / "committee_scaler.npz"
            if candidate.exists():
                scaler_path = candidate
        if scaler_path is not None:
            committee_scaler = CommitteeFeatureScaler.load(scaler_path)
        else:
            committee_scaler = CommitteeFeatureScaler.fit(
                train_arr["market_x"], train_arr["expert_x"], method=preproc["scaler"], clip_value=preproc["clip_value"]
            )
        arr = build_committee_learning_arrays(panel, eval_start, eval_end, **common_kwargs)
        market_x, expert_x = committee_scaler.transform(arr["market_x"], arr["expert_x"])
        ds = CommitteeDataset(
            market_x,
            expert_x,
            arr["target_u"],
            arr["target_best"],
            arr.get("target_u_raw"),
            arr.get("target_return_raw"),
        )
        loader = DataLoader(ds, batch_size=min(int(cfg.get("training", {}).get("batch_size", 64)), max(1, len(ds))), shuffle=False)
        model = _build_committee_model(cfg, market_x.shape[1], expert_x.shape[2], expert_x.shape[1])
        model.load_state_dict(torch.load(checkpoint_path or cfg.get("evaluation", {}).get("checkpoint"), map_location=device))
        model.to(device)
        pred_df = _predict_torch(model, loader, device, "committee", "committee")
        pred_df.insert(0, "date", arr["dates"][: len(pred_df)])
        pred_df = _rename_committee_prediction_columns(pred_df, list(arr["expert_names"]))
        metrics = _compute_committee_metrics(pred_df)
        save_pred_target_plot(
            pd.DataFrame({
                "prediction": pred_df[[c for c in pred_df.columns if c.startswith("pred_prob__")]].max(axis=1),
                "target": (pred_df["pred_best"] == pred_df["target_best"]).astype(float),
            }),
            run_dir / "committee_confidence_vs_hit_eval.png",
        )
    else:
        bundle = build_default_feature_bundle(panel, bond_symbols=bond_symbols)
        split_idx = _resolve_temporal_splits(bundle.dates, cfg["splits"])
        scaler = StandardScaler3D.fit(bundle.features[split_idx["train"]], method=preproc["scaler"], clip_value=preproc["clip_value"])
        if mode == "graph_temporal":
            ds = GraphTemporalDataset(bundle, split_idx["test"], seq_len, scaler)
            loader = DataLoader(ds, batch_size=min(int(cfg.get("training", {}).get("batch_size", 16)), max(1, len(ds))), shuffle=False)
            model = _build_graph_model(cfg, input_dim=bundle.features.shape[-1])
            model.load_state_dict(torch.load(checkpoint_path or cfg.get("evaluation", {}).get("checkpoint"), map_location=device))
            model.to(device)
            pred_df = _predict_torch(model, loader, device, "graph", task)
        else:
            ds = TemporalAssetDataset(bundle, split_idx["test"], seq_len, task, scaler)
            loader = DataLoader(ds, batch_size=min(int(cfg.get("training", {}).get("batch_size", 64)), max(1, len(ds))), shuffle=False)
            name = str(cfg.get("model", {}).get("name", "lstm")).lower()
            if name.startswith("sklearn") or name in {"hist_gb", "random_forest", "rf"}:
                with open(checkpoint_path or cfg.get("evaluation", {}).get("checkpoint"), "rb") as fh:
                    wrapper = pickle.load(fh)
                rows = []
                for b in loader:
                    pred = wrapper.predict(b["x"].numpy().reshape(len(b["x"]), -1))
                    for i in range(len(pred)):
                        tgt = b["y_reg"][i, 0] if task == "regression" else b["y_dir"][i, 0] if task == "direction" else b["y_rank"][i, 0]
                        rows.append({"date_idx": int(b["date_idx"][i].item()), "symbol_idx": int(b["symbol_idx"][i].item()), "prediction": float(pred[i, 0]), "target": float(tgt.item())})
                pred_df = pd.DataFrame(rows)
            else:
                model = _build_temporal_model(cfg, input_dim=bundle.features.shape[-1])
                model.load_state_dict(torch.load(checkpoint_path or cfg.get("evaluation", {}).get("checkpoint"), map_location=device))
                model.to(device)
                pred_df = _predict_torch(model, loader, device, "temporal", task)
        pred_df = _enrich_temporal_prediction_frame(pred_df, bundle, task)
        metrics = _compute_pred_metrics(task, pred_df["prediction"].to_numpy(), pred_df["target_train"].to_numpy())
        metrics.update(_compute_cross_section_metrics(pred_df, top_k=int(cfg.get("evaluation", {}).get("top_k", 5))))
        metrics["n_predictions"] = int(len(pred_df))
        metrics["run_mode"] = mode
        metrics["task"] = task
        _add_temporal_portfolio_metrics(pred_df, bundle, cfg, metrics, run_dir)
        save_pred_target_plot(pred_df, run_dir / "pred_vs_target_eval.png")
        if (run_dir / "portfolio_from_predictions_curve.csv").exists():
            save_portfolio_curve_plot(run_dir / "portfolio_from_predictions_curve.csv", run_dir / "portfolio_from_predictions_nav_eval.png")

    pred_out = Path(predictions_path or run_dir / "predictions_eval.csv")
    pred_df.to_csv(pred_out, index=False)
    metrics["checkpoint"] = checkpoint_value
    (pred_out.parent / "metrics_eval.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    save_summary_row(pred_out.parent, metrics, cfg, split="evaluation_window", artifact_type="eval_run")
    return pred_out.parent
