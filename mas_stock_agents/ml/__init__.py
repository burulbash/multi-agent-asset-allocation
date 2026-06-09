from __future__ import annotations

from typing import Any

from mas_stock_agents.ml.config import ExperimentConfig, MethodMetadata, ResultType

__all__ = ["ExperimentConfig", "MethodMetadata", "ResultType", "run_experiment"]


def __getattr__(name: str) -> Any:
    if name == "run_experiment":
        from mas_stock_agents.ml.experiment import run_experiment

        return run_experiment
    raise AttributeError(name)
