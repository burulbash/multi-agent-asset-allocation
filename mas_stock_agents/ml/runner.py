from __future__ import annotations

import os
from pathlib import Path

from mas_stock_agents.ml.config import RunSummary
from mas_stock_agents.utils.runtime import configure_runtime


def run_ml_agents_pipeline(config_path: str | Path = "configs/quick_smoke.yaml") -> RunSummary:
    from mas_stock_agents.ml.config import load_config
    from mas_stock_agents.ml.experiment import config_needs_torch

    cfg = load_config(config_path)
    configure_runtime(configure_torch=config_needs_torch(cfg))
    from mas_stock_agents.ml.experiment import run_experiment

    return run_experiment(config_path)


def run_from_env() -> RunSummary:
    return run_ml_agents_pipeline(os.environ.get("MAS_STOCK_ML_AGENTS_CONFIG", "configs/quick_smoke.yaml"))


__all__ = ["RunSummary", "run_from_env", "run_ml_agents_pipeline"]
