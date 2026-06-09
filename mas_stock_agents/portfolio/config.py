from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    """Dataset configuration."""

    csv_path: str = "data/market_real_stooq_2007_2025_20etf.csv"
    # Symbols treated as "bond proxies" in strategies.
    bond_symbols: List[str] = field(
        default_factory=lambda: ["TLT", "IEF", "SHY", "LQD", "HYG"]
    )


@dataclass
class EnvConfig:
    """Backtest environment configuration."""

    lookback: int = 60
    # 'weekly' (recommended) or 'daily'
    rebalance: str = "weekly"
    # transaction cost in basis points per unit turnover
    cost_bps: float = 10.0
    # maximum weight per asset (anti-concentration). Use 1.0 to disable.
    max_weight: float = 0.25
    # allow an explicit cash bucket (0 return). If False, portfolio fully invested.
    allow_cash: bool = True


@dataclass
class WalkForwardConfig:
    """Walk-forward evaluation split configuration."""

    enabled: bool = True
    train_years: int = 5
    test_years: int = 1
    step_years: int = 1
    # Optional clip (inclusive). If None, use full dataset range.
    start_date: Optional[str] = None
    end_date: Optional[str] = None


@dataclass
class OutputsConfig:
    out_dir: str = "outputs/portfolio_runs"
    save_weights: bool = False


@dataclass
class AnalysisConfig:
    """Post-run reporting and robustness analysis configuration."""

    generate_report: bool = True
    bootstrap_samples: int = 1000
    bootstrap_confidence: float = 0.95
    bootstrap_seed: int = 123
    pairwise_benchmark: str = "buy_hold_spy"
    top_plot_strategies: List[str] = field(default_factory=list)
    cost_sweep_bps: List[float] = field(default_factory=lambda: [0.0, 5.0, 10.0, 20.0, 30.0])
    cost_sweep_strategies: List[str] = field(
        default_factory=lambda: [
            "buy_hold_spy",
            "equal_weight",
            "risk_parity",
            "expert_low_vol",
            "committee_static",
            "committee_dynamic",
        ]
    )
    committee_focus: List[str] = field(
        default_factory=lambda: [
            "expert_momentum",
            "expert_mean_reversion",
            "expert_low_vol",
            "expert_bond_tilt",
            "committee_static",
            "committee_dynamic",
            "committee_learned_attention",
        ]
    )


@dataclass
class PortfolioExperimentConfig:
    """Top-level portfolio experiment configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    walkforward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    strategies: List[str] = field(
        default_factory=lambda: [
            "buy_hold_spy",
            "equal_weight",
            "risk_parity",
            "sixty_forty",
            "expert_momentum",
            "expert_mean_reversion",
            "expert_low_vol",
            "expert_bond_tilt",
            "committee_static",
            "committee_dynamic",
        ]
    )
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])


def _apply_aliases(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize old/new YAML key variants."""

    if "portfolio" in raw and isinstance(raw.get("portfolio"), dict):
        raw = {**raw["portfolio"]}

    outputs = raw.get("outputs")
    if isinstance(outputs, dict):
        if "out_dir" not in outputs and "dir" in outputs:
            outputs = {**outputs, "out_dir": outputs.get("dir")}
        raw = {**raw, "outputs": outputs}

    env = raw.get("env")
    if isinstance(env, dict) and "cash_asset" in env and "allow_cash" not in env:
        env = {**env, "allow_cash": env.get("cash_asset")}
        raw = {**raw, "env": env}

    return raw


_ALIAS_STRATEGIES = {
    "bench_buy_hold_spy": "buy_hold_spy",
    "bench_equal_weight": "equal_weight",
    "bench_risk_parity": "risk_parity",
    "bench_60_40": "sixty_forty",
}


def _normalize_strategies(values: List[str]) -> List[str]:
    out: List[str] = []
    for s in values:
        ss = str(s).strip()
        out.append(_ALIAS_STRATEGIES.get(ss, ss))
    return out


def load_portfolio_config(path: str | Path) -> PortfolioExperimentConfig:
    """Load YAML config into dataclasses.

    The loader is intentionally permissive: it ignores unknown keys and supports
    several aliases to reduce friction during experiments.
    """

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("YAML config must be a mapping at the top level")
    raw = _apply_aliases(raw)

    cfg = PortfolioExperimentConfig()

    data = raw.get("data")
    if isinstance(data, dict):
        if "csv_path" in data:
            cfg.data.csv_path = str(data["csv_path"])
        if "bond_symbols" in data and isinstance(data["bond_symbols"], list):
            cfg.data.bond_symbols = [str(x) for x in data["bond_symbols"]]

    env = raw.get("env") or raw.get("portfolio_env")
    if isinstance(env, dict):
        cfg.env.lookback = int(env.get("lookback", cfg.env.lookback))
        cfg.env.rebalance = str(env.get("rebalance", cfg.env.rebalance)).lower()
        cfg.env.cost_bps = float(env.get("cost_bps", cfg.env.cost_bps))
        cfg.env.max_weight = float(env.get("max_weight", cfg.env.max_weight))
        cfg.env.allow_cash = bool(env.get("allow_cash", cfg.env.allow_cash))

    wf = raw.get("walkforward")
    if isinstance(wf, dict):
        cfg.walkforward.enabled = bool(wf.get("enabled", cfg.walkforward.enabled))
        cfg.walkforward.train_years = int(wf.get("train_years", cfg.walkforward.train_years))
        cfg.walkforward.test_years = int(wf.get("test_years", cfg.walkforward.test_years))
        cfg.walkforward.step_years = int(wf.get("step_years", cfg.walkforward.step_years))
        cfg.walkforward.start_date = wf.get("start_date", cfg.walkforward.start_date)
        cfg.walkforward.end_date = wf.get("end_date", cfg.walkforward.end_date)

    out = raw.get("outputs")
    if isinstance(out, dict):
        cfg.outputs.out_dir = str(out.get("out_dir", cfg.outputs.out_dir))
        cfg.outputs.save_weights = bool(out.get("save_weights", cfg.outputs.save_weights))

    analysis = raw.get("analysis")
    if isinstance(analysis, dict):
        cfg.analysis.generate_report = bool(analysis.get("generate_report", cfg.analysis.generate_report))
        cfg.analysis.bootstrap_samples = int(analysis.get("bootstrap_samples", cfg.analysis.bootstrap_samples))
        cfg.analysis.bootstrap_confidence = float(analysis.get("bootstrap_confidence", cfg.analysis.bootstrap_confidence))
        cfg.analysis.bootstrap_seed = int(analysis.get("bootstrap_seed", cfg.analysis.bootstrap_seed))
        cfg.analysis.pairwise_benchmark = str(analysis.get("pairwise_benchmark", cfg.analysis.pairwise_benchmark))
        if isinstance(analysis.get("top_plot_strategies"), list):
            cfg.analysis.top_plot_strategies = [str(x) for x in analysis["top_plot_strategies"]]
        if isinstance(analysis.get("cost_sweep_bps"), list):
            cfg.analysis.cost_sweep_bps = [float(x) for x in analysis["cost_sweep_bps"]]
        if isinstance(analysis.get("cost_sweep_strategies"), list):
            cfg.analysis.cost_sweep_strategies = _normalize_strategies([str(x) for x in analysis["cost_sweep_strategies"]])
        if isinstance(analysis.get("committee_focus"), list):
            cfg.analysis.committee_focus = _normalize_strategies([str(x) for x in analysis["committee_focus"]])

    strategies = raw.get("strategies")
    if isinstance(strategies, list):
        cfg.strategies = _normalize_strategies([str(s) for s in strategies])
    elif isinstance(strategies, dict):
        cfg.strategies = _normalize_strategies([str(k) for k in strategies.keys()])

    seeds = raw.get("seeds")
    if isinstance(seeds, list) and seeds:
        cfg.seeds = [int(s) for s in seeds]

    return cfg
