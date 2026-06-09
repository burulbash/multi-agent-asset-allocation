from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from mas_stock_agents.ml.backtesting.accounting import BacktestResult
from mas_stock_agents.ml.backtesting.metrics import bootstrap_ci, drawdown_curve, drawdown_duration, yearly_returns
from mas_stock_agents.ml.config import ExperimentConfig, config_hash, dump_config
from mas_stock_agents.ml.reporting.tables import results_table, split_leaderboards


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def save_run_outputs(
    run_dir: Path,
    cfg: ExperimentConfig,
    results: dict[str, BacktestResult],
    extra_tables: dict[str, pd.DataFrame] | None = None,
) -> None:
    tables = run_dir / "tables"
    curves = run_dir / "curves"
    figures = run_dir / "figures"
    for path in [tables, curves, figures]:
        path.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(dump_config(cfg), sort_keys=False), encoding="utf-8")
    metadata = {
        "python": sys.version,
        "platform": platform.platform(),
        "config_hash": config_hash(cfg),
        "seed": cfg.training.seed,
        "git_commit": _git_commit(),
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    all_table = results_table(results)
    clean, diagnostic = split_leaderboards(all_table)
    clean.to_csv(tables / "main_leaderboard_clean.csv", index=False)
    diagnostic.to_csv(tables / "diagnostic_upper_bounds.csv", index=False)
    all_table.to_csv(tables / "all_methods_with_metadata.csv", index=False)

    nav_frames = []
    drawdown_frames = []
    weights_frames = []
    yearly_frames = []
    dd_rows = []
    ci_rows = []
    for name, result in results.items():
        nav = result.nav.copy()
        nav["method"] = name
        nav_frames.append(nav)
        dd = drawdown_curve(result.nav)
        dd["method"] = name
        drawdown_frames.append(dd)
        weights = result.weights.copy()
        weights["method"] = name
        weights_frames.append(weights)
        yr = yearly_returns(result.nav)
        yr["method"] = name
        yearly_frames.append(yr)
        dd_rows.append({"method": name, "drawdown_duration": drawdown_duration(result.nav)})
        ci_rows.append(
            {"method": name, **bootstrap_ci(result.returns, samples=cfg.statistics.bootstrap_samples, seed=cfg.statistics.bootstrap_seed)}
        )
    pd.concat(nav_frames, ignore_index=True).to_csv(curves / "nav_curves.csv", index=False)
    pd.concat(drawdown_frames, ignore_index=True).to_csv(curves / "drawdown_curves.csv", index=False)
    pd.concat(weights_frames, ignore_index=True).to_csv(curves / "weights_long.csv", index=False)
    yearly_table = pd.concat(yearly_frames, ignore_index=True)
    drawdown_table = pd.DataFrame(dd_rows)
    yearly_table.to_csv(tables / "yearly_returns.csv", index=False)
    drawdown_table.to_csv(tables / "drawdown_summary.csv", index=False)
    _stability_leaderboard(all_table, drawdown_table, yearly_table).to_csv(tables / "stability_leaderboard.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(tables / "bootstrap_confidence_intervals.csv", index=False)
    for name, table in (extra_tables or {}).items():
        table.to_csv(tables / f"{name}.csv", index=False)


def _stability_leaderboard(all_table: pd.DataFrame, drawdown_table: pd.DataFrame, yearly_table: pd.DataFrame) -> pd.DataFrame:
    if all_table.empty:
        return pd.DataFrame()
    out = all_table.merge(drawdown_table, on="method", how="left")
    if not yearly_table.empty:
        yearly_consistency = yearly_table.assign(positive=yearly_table["return"] > 0).groupby("method")["positive"].mean().reset_index()
        yearly_consistency = yearly_consistency.rename(columns={"positive": "yearly_consistency"})
        out = out.merge(yearly_consistency, on="method", how="left")
    else:
        out["yearly_consistency"] = 0.0
    out["abs_max_drawdown"] = out["max_drawdown"].abs()
    rank_cols = {
        "sharpe": False,
        "calmar": False,
        "cagr": False,
        "yearly_consistency": False,
        "abs_max_drawdown": True,
        "volatility": True,
        "drawdown_duration": True,
        "avg_turnover": True,
    }
    score_parts = []
    for col, ascending in rank_cols.items():
        if col in out:
            rank = out[col].fillna(0.0).rank(ascending=ascending, pct=True)
            score_parts.append(1.0 - rank if ascending else rank)
    out["stability_rank_score"] = sum(score_parts) / max(len(score_parts), 1)
    keep = [
        "method",
        "result_type",
        "selection_protocol",
        "uses_test_for_selection",
        "stability_rank_score",
        "sharpe",
        "calmar",
        "cagr",
        "total_return",
        "max_drawdown",
        "volatility",
        "drawdown_duration",
        "yearly_consistency",
        "avg_turnover",
        "avg_exposure",
        "avg_cash_weight",
    ]
    return out[[col for col in keep if col in out]].sort_values("stability_rank_score", ascending=False)
