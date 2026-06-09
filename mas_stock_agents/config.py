from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    path: str
    n_steps: int


@dataclass
class MarketConfig:
    initial_cash: float
    tick_size: float
    base_spread_bps: float
    depth_levels: int
    level_qty: int
    commission_bps: float
    impact_bps: float


@dataclass
class PortfolioConfig:
    max_position_abs: int
    allow_short: bool


@dataclass
class AssetConfig:
    symbol: str
    kind: str  # equity | bond


@dataclass
class SimulationConfig:
    outputs_dir: str
    plot: bool
    log_every: int


@dataclass
class RootConfig:
    seed: int
    data: DataConfig
    market: MarketConfig
    portfolio: PortfolioConfig
    assets: List[AssetConfig]
    agents: Dict[str, Any]
    simulation: SimulationConfig
    marl: Optional[Dict[str, Any]] = None


def load_config(path: str) -> RootConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    data = DataConfig(**raw["data"])
    market = MarketConfig(**raw["market"])
    portfolio = PortfolioConfig(**raw["portfolio"])
    assets = [AssetConfig(**a) for a in raw["assets"]]
    simulation = SimulationConfig(**raw["simulation"])
    marl = raw.get("marl")

    return RootConfig(
        seed=int(raw["seed"]),
        data=data,
        market=market,
        portfolio=portfolio,
        assets=assets,
        agents=raw.get("agents", {}),
        simulation=simulation,
        marl=marl,
    )
