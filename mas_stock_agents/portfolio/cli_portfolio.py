from __future__ import annotations

from pathlib import Path

from .config import load_portfolio_config
from .experiment import run_experiment


def run_portfolio(config_path: str) -> None:
    cfg = load_portfolio_config(config_path)
    out = run_experiment(cfg)
    print(f"Portfolio experiment finished. Outputs written to: {out}")
    report_dir = Path(out) / "report"
    plots_dir = Path(out) / "plots"
    if report_dir.exists():
        print(f"Report tables: {report_dir}")
    if plots_dir.exists():
        print(f"Plots: {plots_dir}")
