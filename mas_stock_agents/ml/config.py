from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class ResultType(str, Enum):
    BASELINE = "baseline"
    SUPERVISED = "supervised"
    VALIDATION_SELECTED = "validation_selected"
    WALK_FORWARD = "walk_forward"
    DIAGNOSTIC_UPPER_BOUND = "diagnostic_upper_bound"
    ORACLE = "oracle"


@dataclass(frozen=True)
class MethodMetadata:
    name: str
    result_type: ResultType
    selection_protocol: str
    uses_test_for_selection: bool
    description: str = ""


@dataclass(frozen=True)
class SplitConfig:
    train_start: str = "2017-01-01"
    train_end: str = "2020-12-31"
    valid_start: str = "2021-01-01"
    valid_end: str = "2021-12-31"
    test_start: str = "2022-01-01"
    test_end: str = "2022-12-31"
    horizons: list[int] = field(default_factory=lambda: [1, 5, 21])
    purge_embargo: bool = True
    embargo_days: int = 21


@dataclass(frozen=True)
class FeatureConfig:
    windows: list[int] = field(default_factory=lambda: [5, 20, 60])
    include_symbol_dummies: bool = True


@dataclass(frozen=True)
class PortfolioConfig:
    top_k: int = 4
    max_weight: float = 0.40
    transaction_cost_bps: float = 5.0
    cash_rate: float = 0.0
    allocation_temperature: float = 0.50
    normalize_to_full_exposure: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    ridge_alpha: float = 2.0
    elastic_net_alpha: float = 0.001
    elastic_net_l1_ratio: float = 0.10
    random_state: int = 42
    tree_n_estimators: int = 64
    mlp_max_iter: int = 250


@dataclass(frozen=True)
class RankingConfig:
    enabled: bool = True
    epochs: int = 4
    batch_size_dates: int = 16
    lr: float = 0.001
    weight_decay: float = 0.0001
    hidden_dim: int = 96
    dropout: float = 0.10
    temporal_lookback: int = 30
    temporal_d_model: int = 48
    temporal_layers: int = 1
    graph_adjacency_window: int = 30
    pairwise_weight: float = 0.60
    listwise_weight: float = 0.40
    topk_pairwise_weight: float = 0.25
    portfolio_weight: float = 0.15
    portfolio_temperature: float = 0.35
    portfolio_concentration_penalty: float = 0.02
    portfolio_downside_penalty: float = 0.25
    direction_weight: float = 0.10
    topk_loss_k: int = 4
    horizon_weights: dict[int, float] = field(default_factory=lambda: {1: 0.20, 5: 0.35, 21: 0.45})


@dataclass(frozen=True)
class ControllerConfig:
    random_search_trials: int = 64
    max_blend_agents: int = 4
    walk_forward_train_years: int = 2
    marl_episodes: int = 4
    marl_seeds: list[int] = field(default_factory=lambda: [42, 143, 244])
    marl_action_levels: list[float] = field(default_factory=lambda: [0.0, 0.5, 1.0])
    marl_batch_size: int = 16
    marl_warmup_steps: int = 16
    marl_buffer_size: int = 5000
    marl_gamma: float = 0.95
    marl_lr: float = 0.001
    marl_target_tau: float = 0.02
    marl_epsilon_start: float = 0.80
    marl_epsilon_end: float = 0.05
    marl_epsilon_decay: float = 0.92
    drawdown_penalty: float = 0.25
    turnover_penalty: float = 0.03
    correlation_penalty: float = 0.05
    utility_temperature_grid: list[float] = field(default_factory=lambda: [0.25, 0.50, 0.75, 1.00])
    utility_cash_threshold: float = 0.0
    signal_moe_trials: int = 48
    signal_moe_max_signals: int = 5
    signal_moe_top_k_grid: list[int] = field(default_factory=lambda: [3, 4, 5])
    signal_moe_temperature_grid: list[float] = field(default_factory=lambda: [0.25, 0.50, 0.75])
    champion_weight_grid: list[float] = field(default_factory=lambda: [0.55, 0.65, 0.75, 0.85, 0.95])
    champion_satellite_max_weight: float = 0.20
    champion_max_satellites: int = 4
    champion_smoothing_grid: list[float] = field(default_factory=lambda: [0.0, 0.2, 0.4, 0.6])
    champion_smoothing_score_tolerance: float = 0.01
    online_hedge_eta_grid: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0, 8.0])
    online_hedge_reward_scale: float = 100.0


@dataclass(frozen=True)
class DiagnosticsConfig:
    expost_policy_blend_enabled: bool = False
    oracle_enabled: bool = False


@dataclass(frozen=True)
class StatisticsConfig:
    bootstrap_samples: int = 200
    bootstrap_seed: int = 42


@dataclass(frozen=True)
class ReportingConfig:
    save_daily_scores: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    data_path: str = "data/sample_market_panel.csv"
    output_dir: str = "outputs/runs"
    run_name: str | None = None
    overwrite_output: bool = False
    split: SplitConfig = field(default_factory=SplitConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    controllers: ControllerConfig = field(default_factory=ControllerConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    statistics: StatisticsConfig = field(default_factory=StatisticsConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    enabled_methods: list[str] = field(
        default_factory=lambda: [
            "equal_weight",
            "buy_and_hold_market_proxy",
            "momentum",
            "low_volatility",
            "defensive_rule",
            "drawdown_recovery",
            "supervised_ridge",
            "supervised_elastic_net",
            "mh_ridge_1d",
            "mh_ridge_5d",
            "mh_ridge_21d",
            "mh_elastic_net_1d",
            "mh_elastic_net_5d",
            "mh_elastic_net_21d",
            "hist_gradient_boosting",
            "random_forest",
            "extra_trees",
            "supervised_mlp",
            "residual_alpha_rank_21d",
            "volatility_adjusted_rank_21d",
            "downside_safe_rank_21d",
            "mean_reversion_5d",
            "trend_rank_63d",
            "sharpe_rank_21d",
            "tabular_mlp_rank_21d",
            "tabular_mlp_rank_multihorizon",
            "temporal_transformer_rank_21d",
            "temporal_transformer_rank_multihorizon",
            "graph_temporal_rank_21d_identity",
            "graph_temporal_rank_21d_corr",
            "static_validation_weighted_blend",
            "random_simplex_policy_validated",
            "random_simplex_policy_walk_forward",
            "diversity_aware_dominance_validated",
            "pareto_filtered_ensemble_validated",
            "signal_moe_gate_validated",
            "utility_meta_controller",
            "marl_idqn_policy",
        ]
    )


@dataclass(frozen=True)
class RunSummary:
    run_dir: Path
    metrics_path: Path
    curves_path: Path
    n_methods: int
    n_train_rows: int
    n_valid_rows: int
    n_test_rows: int


def _section(cls: type[Any], raw: dict[str, Any], section_name: str) -> Any:
    names = {item.name for item in fields(cls)}
    unknown = sorted(set(raw) - names)
    if unknown:
        raise ValueError(f"Unknown config keys in section '{section_name}': {unknown}")
    return cls(**{key: value for key, value in raw.items() if key in names})


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    root = raw.get("experiment", raw.get("ml_agents", raw))
    allowed_root = {
        "data_path",
        "output_dir",
        "run_name",
        "overwrite_output",
        "split",
        "splits",
        "data",
        "output",
        "features",
        "portfolio",
        "training",
        "ranking",
        "controllers",
        "dominance",
        "second_level",
        "diagnostics",
        "statistics",
        "reporting",
        "enabled_methods",
    }
    unknown_root = sorted(set(root) - allowed_root)
    if unknown_root:
        raise ValueError(f"Unknown config keys at root: {unknown_root}")
    if "splits" in root and "split" not in root:
        root["split"] = root.pop("splits")
    if "second_level" in root and "controllers" not in root:
        root["controllers"] = root.pop("second_level")
    data_section = root.get("data", {})
    output_section = root.get("output", {})
    if isinstance(data_section, dict):
        split_names = {item.name for item in fields(SplitConfig)}
        unknown_data = sorted(set(data_section) - ({"path"} | split_names))
        if unknown_data:
            raise ValueError(f"Unknown config keys in section 'data': {unknown_data}")
        data_path = root.get("data_path", data_section.get("path", ExperimentConfig.data_path))
    else:
        data_path = root.get("data_path", ExperimentConfig.data_path)
    if isinstance(output_section, dict):
        unknown_output = sorted(set(output_section) - {"dir", "path", "overwrite"})
        if unknown_output:
            raise ValueError(f"Unknown config keys in section 'output': {unknown_output}")
        output_dir = root.get("output_dir", output_section.get("dir", output_section.get("path", ExperimentConfig.output_dir)))
        overwrite_output = bool(root.get("overwrite_output", output_section.get("overwrite", ExperimentConfig.overwrite_output)))
    else:
        output_dir = root.get("output_dir", ExperimentConfig.output_dir)
        overwrite_output = bool(root.get("overwrite_output", ExperimentConfig.overwrite_output))
    split_raw = root.get("split", {})
    if not split_raw and isinstance(data_section, dict):
        split_raw = {key: value for key, value in data_section.items() if key in split_names}
    return ExperimentConfig(
        data_path=data_path,
        output_dir=output_dir,
        run_name=root.get("run_name"),
        overwrite_output=overwrite_output,
        split=_section(SplitConfig, split_raw, "split"),
        features=_section(FeatureConfig, root.get("features", {}), "features"),
        portfolio=_section(PortfolioConfig, root.get("portfolio", {}), "portfolio"),
        training=_section(TrainingConfig, root.get("training", {}), "training"),
        ranking=_section(RankingConfig, root.get("ranking", {}), "ranking"),
        controllers=_section(ControllerConfig, root.get("controllers", root.get("dominance", {})), "controllers"),
        diagnostics=_section(DiagnosticsConfig, root.get("diagnostics", {}), "diagnostics"),
        statistics=_section(StatisticsConfig, root.get("statistics", {}), "statistics"),
        reporting=_section(ReportingConfig, root.get("reporting", {}), "reporting"),
        enabled_methods=list(root.get("enabled_methods", ExperimentConfig().enabled_methods)),
    )


def dump_config(cfg: ExperimentConfig) -> dict[str, Any]:
    return asdict(cfg)


def config_hash(cfg: ExperimentConfig) -> str:
    payload = json.dumps(dump_config(cfg), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
