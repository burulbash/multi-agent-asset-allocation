from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .backtest import run_backtest
from .config import PortfolioExperimentConfig
from .metrics import compute_metrics
from .panel import load_panel_from_csv
from .reporting import generate_research_pack
from .strategies import StrategyContext, create_strategy
from .walkforward import generate_walkforward_splits


def _now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def run_experiment(cfg: PortfolioExperimentConfig) -> Path:
    data_path = Path(cfg.data.csv_path)
    if not data_path.exists():
        data_path = Path(__file__).resolve().parents[2] / cfg.data.csv_path

    panel = load_panel_from_csv(str(data_path))

    out_root = Path(cfg.outputs.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / f"portfolio_run_{_now_id()}"
    run_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "dataset_csv": str(data_path.as_posix()),
        "dataset_sha256": _sha256(data_path),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "symbols": panel.symbols,
        "dates": {
            "min": str(panel.dates.min().date()),
            "max": str(panel.dates.max().date()),
            "n": int(len(panel.dates)),
        },
        "evaluation_mode": "rolling_out_of_sample_walk_forward",
        "evaluation_note": (
            "The calendar walk-forward schedule is used for rolling out-of-sample evaluation. "
            "Train windows are used only when a strategy implements explicit calibration/fit. "
            "Rule-based baselines remain parameter-free."
        ),
        "canonical_entrypoint": "python -m mas_stock_agents.cli portfolio --config <path>",
    }
    _write_json(run_dir / "run_meta.json", meta)

    splits = generate_walkforward_splits(
        panel.dates,
        train_years=cfg.walkforward.train_years,
        test_years=cfg.walkforward.test_years,
        step_years=cfg.walkforward.step_years,
        start_date=cfg.walkforward.start_date,
        end_date=cfg.walkforward.end_date,
    )
    if not splits:
        raise RuntimeError("No walk-forward splits produced. Check start/end dates.")

    pd.DataFrame(
        [
            {
                "split": i,
                "train_start": str(s.train_start.date()),
                "train_end": str(s.train_end.date()),
                "test_start": str(s.test_start.date()),
                "test_end": str(s.test_end.date()),
            }
            for i, s in enumerate(splits)
        ]
    ).to_csv(run_dir / "walkforward_splits.csv", index=False)

    rows: List[Dict[str, Any]] = []

    for split_idx, split in enumerate(splits):
        split_dir = run_dir / f"split_{split_idx:02d}_{split.test_start.date()}_{split.test_end.date()}"
        split_dir.mkdir(parents=True, exist_ok=True)

        for seed in cfg.seeds:
            for strat_name in cfg.strategies:
                strat = create_strategy(
                    strat_name,
                    symbols=panel.symbols,
                    bond_symbols=cfg.data.bond_symbols,
                    max_weight=cfg.env.max_weight,
                )
                ctx = StrategyContext(
                    bond_symbols=list(cfg.data.bond_symbols),
                    max_weight=cfg.env.max_weight,
                    allow_cash=cfg.env.allow_cash,
                )

                strat.fit(
                    panel=panel,
                    train_start=split.train_start,
                    train_end=split.train_end,
                    lookback=cfg.env.lookback,
                    rebalance=cfg.env.rebalance,
                    cost_bps=cfg.env.cost_bps,
                    ctx=ctx,
                    seed=seed,
                )

                res = run_backtest(
                    panel=panel,
                    strategy=strat,
                    start_date=split.test_start,
                    end_date=split.test_end,
                    lookback=cfg.env.lookback,
                    rebalance=cfg.env.rebalance,
                    cost_bps=cfg.env.cost_bps,
                    ctx=ctx,
                    seed=seed,
                    save_weights=cfg.outputs.save_weights,
                )

                m = compute_metrics(
                    dates=res.dates,
                    equity=res.equity,
                    net_ret=res.net_ret,
                    turnover=res.turnover,
                    cost=res.cost,
                )

                tag = f"{strat_name}__seed{seed}"
                curves_path = split_dir / f"curves__{tag}.csv"
                weights_path = split_dir / f"weights__{tag}.csv"
                metrics_path = split_dir / f"metrics__{tag}.json"

                df_curves = pd.DataFrame(
                    {
                        "date": res.dates.strftime("%Y-%m-%d"),
                        "equity": res.equity,
                        "net_ret": res.net_ret,
                        "turnover": res.turnover,
                        "cost": res.cost,
                    }
                )
                df_curves.to_csv(curves_path, index=False)

                if cfg.outputs.save_weights and res.weights.shape[0] == len(res.dates):
                    df_w = pd.DataFrame(res.weights, columns=panel.symbols + ["CASH"])
                    df_w.insert(0, "date", res.dates.strftime("%Y-%m-%d"))
                    df_w.to_csv(weights_path, index=False)
                elif weights_path.exists():
                    weights_path.unlink(missing_ok=True)

                diagnostics = strat.diagnostics()
                for name, obj in diagnostics.items():
                    if isinstance(obj, pd.DataFrame) and not obj.empty:
                        obj.to_csv(split_dir / f"{name}__{tag}.csv", index=False)
                    elif obj:
                        _write_json(split_dir / f"{name}__{tag}.json", obj)

                _write_json(metrics_path, m)

                rows.append(
                    {
                        "split": split_idx,
                        "train_start": str(split.train_start.date()),
                        "train_end": str(split.train_end.date()),
                        "test_start": str(split.test_start.date()),
                        "test_end": str(split.test_end.date()),
                        "seed": seed,
                        "strategy": strat_name,
                        **m,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "summary_all.csv", index=False)
    df.to_csv(run_dir / "summary_rows.csv", index=False)

    grp_cols = ["split", "train_start", "train_end", "test_start", "test_end", "strategy"]
    agg = df.groupby(grp_cols).agg(
        {metric: ["mean", "std", "median"] for metric in [
            "total_return",
            "cagr",
            "volatility",
            "downside_volatility",
            "sharpe",
            "sortino",
            "calmar",
            "max_drawdown",
            "var_95",
            "cvar_95",
            "turnover",
            "rebalance_count",
            "avg_cost",
            "hit_rate",
        ]}
    )
    agg.columns = ["_".join(c).strip("_") for c in agg.columns.to_flat_index()]
    agg = agg.reset_index()
    agg.to_csv(run_dir / "summary_by_split.csv", index=False)

    agg2 = df.groupby(["strategy"]).agg(
        {metric: ["mean", "std", "median"] for metric in [
            "total_return",
            "cagr",
            "volatility",
            "downside_volatility",
            "sharpe",
            "sortino",
            "calmar",
            "max_drawdown",
            "var_95",
            "cvar_95",
            "turnover",
            "rebalance_count",
            "avg_cost",
            "hit_rate",
        ]}
    )
    agg2.columns = ["_".join(c).strip("_") for c in agg2.columns.to_flat_index()]
    agg2 = agg2.reset_index()
    agg2.to_csv(run_dir / "summary_by_strategy.csv", index=False)
    agg2.to_csv(run_dir / "summary_aggregate.csv", index=False)

    if cfg.analysis.generate_report:
        generate_research_pack(run_dir, cfg)

    return run_dir
