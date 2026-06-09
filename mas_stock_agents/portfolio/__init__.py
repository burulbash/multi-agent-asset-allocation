"""Portfolio management (daily data) subpackage.

This package is intentionally independent from the existing LOB / order-book
simulation code.

It implements:
- Loading the *real* panel dataset (date × symbol)
- Portfolio backtesting with transaction costs and rebalancing
- Expert committee (multi-agent) and aggregation (static/dynamic)
- Walk-forward evaluation and metrics
"""

from .config import PortfolioExperimentConfig, load_portfolio_config
from .experiment import run_experiment

__all__ = [
    "PortfolioExperimentConfig",
    "load_portfolio_config",
    "run_experiment",
]
