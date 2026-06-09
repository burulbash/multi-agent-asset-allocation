from __future__ import annotations

import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from mas_stock_agents.data.loading import load_market_panel
from mas_stock_agents.ml.agents.rule_based import build_rule_based_weights
from mas_stock_agents.ml.agents.specialized import build_specialized_scores
from mas_stock_agents.ml.agents.supervised import build_supervised_scores
from mas_stock_agents.ml.backtesting.accounting import BacktestResult, run_backtest
from mas_stock_agents.ml.backtesting.portfolio import returns_wide, weights_from_scores
from mas_stock_agents.ml.config import ExperimentConfig, RunSummary, load_config
from mas_stock_agents.ml.controllers.bandits import run_online_hedge_ml_only
from mas_stock_agents.ml.controllers.champion import run_best_validation_agent, run_champion_plus_validated, run_smoothed_champion_validated
from mas_stock_agents.ml.controllers.common import agent_returns
from mas_stock_agents.ml.controllers.diagnostics import run_diagnostic_upper_bounds
from mas_stock_agents.ml.controllers.policy_search import (
    run_diversity_aware_validated,
    run_pareto_filtered_validated,
    run_random_simplex_validated,
    run_random_simplex_walk_forward,
)
from mas_stock_agents.ml.controllers.regime import detect_simple_regime, run_regime_specialized_validated
from mas_stock_agents.ml.controllers.signal_moe import run_signal_moe_aggressive_validated, run_signal_moe_validated
from mas_stock_agents.ml.controllers.utility_meta import run_utility_meta_controller
from mas_stock_agents.ml.controllers.validation_weighted import run_static_validation_weighted
from mas_stock_agents.ml.features import build_features
from mas_stock_agents.ml.registry import default_registry
from mas_stock_agents.ml.reporting.export import save_run_outputs
from mas_stock_agents.ml.splits import split_by_time, validate_ordered_splits
from mas_stock_agents.utils.logging import configure_logging
from mas_stock_agents.utils.paths import resolve_project_path
from mas_stock_agents.utils.random import set_seed

LOGGER = logging.getLogger(__name__)
NEURAL_RANKING_METHODS = {
    "tabular_mlp_rank_21d",
    "tabular_mlp_rank_multihorizon",
    "temporal_transformer_rank_21d",
    "temporal_transformer_rank_multihorizon",
    "graph_temporal_rank_21d_identity",
    "graph_temporal_rank_21d_corr",
}


def config_needs_torch(cfg: ExperimentConfig) -> bool:
    return (
        cfg.ranking.enabled and bool(set(cfg.enabled_methods).intersection(NEURAL_RANKING_METHODS))
    ) or "marl_idqn_policy" in cfg.enabled_methods


def _run_dir(cfg: ExperimentConfig) -> Path:
    root = resolve_project_path(cfg.output_dir)
    name = cfg.run_name or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    return root / name


def _prepare_run_dir(run_dir: Path, output_root: Path, *, overwrite: bool) -> None:
    if not run_dir.exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        return
    resolved_run = run_dir.resolve()
    resolved_root = output_root.resolve()
    if not overwrite:
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    if resolved_run == resolved_root or resolved_root not in resolved_run.parents:
        raise ValueError(f"Refusing to overwrite unsafe run directory: {run_dir}")
    shutil.rmtree(resolved_run)
    run_dir.mkdir(parents=True, exist_ok=True)


def run_experiment(
    config: ExperimentConfig | str | Path, data_path: str | Path | None = None, output_dir: str | Path | None = None
) -> RunSummary:
    cfg = load_config(config) if isinstance(config, (str, Path)) else config
    if data_path is not None:
        cfg = ExperimentConfig(**{**cfg.__dict__, "data_path": str(data_path)})
    if output_dir is not None:
        cfg = ExperimentConfig(**{**cfg.__dict__, "output_dir": str(output_dir)})
    validate_ordered_splits(cfg.split)
    registry = default_registry()
    unknown_methods = sorted(set(cfg.enabled_methods) - set(registry.methods))
    if unknown_methods:
        raise ValueError(f"Unknown enabled_methods: {unknown_methods}")
    run_dir = _run_dir(cfg)
    _prepare_run_dir(run_dir, resolve_project_path(cfg.output_dir), overwrite=cfg.overwrite_output)
    configure_logging(run_dir)
    set_seed(cfg.training.seed, seed_torch=config_needs_torch(cfg))
    LOGGER.info("Starting experiment in %s", run_dir)

    panel = load_market_panel(resolve_project_path(cfg.data_path), create_if_missing=False)
    table, feature_cols, symbols = build_features(panel, cfg.features, cfg.split)
    splits = split_by_time(table, cfg.split)
    LOGGER.info("Rows after split: train=%d valid=%d test=%d", len(splits.train), len(splits.valid), len(splits.test))

    weights_all, score_tables = _build_method_weights(table, splits.train, splits.valid, feature_cols, symbols, cfg)
    base_methods = [name for name in weights_all if name in cfg.enabled_methods]

    split_returns = {
        "train": returns_wide(splits.train),
        "valid": returns_wide(splits.valid),
        "test": returns_wide(splits.test),
    }
    base_results: dict[str, dict[str, BacktestResult]] = {"train": {}, "valid": {}, "test": {}}
    for name in base_methods:
        metadata = registry.require(name)
        normalize = name != "defensive_rule"
        max_weight = 1.0 if name == "buy_and_hold_market_proxy" else cfg.portfolio.max_weight
        for split_name, ret in split_returns.items():
            base_results[split_name][name] = run_backtest(
                ret,
                weights_all[name],
                metadata=metadata,
                cost_bps=cfg.portfolio.transaction_cost_bps,
                cash_rate=cfg.portfolio.cash_rate,
                normalize_to_full_exposure=normalize,
                max_weight=max_weight,
            )

    final_results = dict(base_results["test"])
    extra_tables: dict[str, pd.DataFrame] = {}

    valid_agent_returns = agent_returns(base_results["valid"])
    train_agent_returns = agent_returns(base_results["train"])
    test_agent_returns = agent_returns(base_results["test"])
    all_agent_returns = pd.concat([train_agent_returns, valid_agent_returns, test_agent_returns], ignore_index=True)

    if "static_validation_weighted_blend" in cfg.enabled_methods:
        result, spec = run_static_validation_weighted(
            base_results["valid"], weights_all, split_returns["test"], registry.require("static_validation_weighted_blend"), cfg.portfolio
        )
        final_results[result.metadata.name] = result
        extra_tables["static_validation_weighted_spec"] = spec

    if "random_simplex_policy_validated" in cfg.enabled_methods:
        result, trials, spec = run_random_simplex_validated(
            valid_agent_returns,
            weights_all,
            split_returns["test"],
            registry.require("random_simplex_policy_validated"),
            cfg.portfolio,
            cfg.controllers,
            cfg.training.seed,
        )
        final_results[result.metadata.name] = result
        extra_tables["random_simplex_validated_trials"] = trials
        extra_tables["random_simplex_validated_spec"] = spec

    if "random_simplex_policy_walk_forward" in cfg.enabled_methods:
        result, selected = run_random_simplex_walk_forward(
            all_agent_returns,
            weights_all,
            split_returns["test"],
            registry.require("random_simplex_policy_walk_forward"),
            cfg.portfolio,
            cfg.controllers,
            cfg.training.seed + 17,
        )
        final_results[result.metadata.name] = result
        extra_tables["random_simplex_walk_forward_selected"] = selected

    if "diversity_aware_dominance_validated" in cfg.enabled_methods:
        result, trials, spec = run_diversity_aware_validated(
            valid_agent_returns,
            weights_all,
            split_returns["test"],
            registry.require("diversity_aware_dominance_validated"),
            cfg.portfolio,
            cfg.controllers,
            cfg.training.seed + 23,
        )
        final_results[result.metadata.name] = result
        extra_tables["diversity_aware_dominance_trials"] = trials
        extra_tables["diversity_aware_dominance_spec"] = spec

    if "pareto_filtered_ensemble_validated" in cfg.enabled_methods:
        result, trials, spec = run_pareto_filtered_validated(
            valid_agent_returns,
            weights_all,
            split_returns["test"],
            registry.require("pareto_filtered_ensemble_validated"),
            cfg.portfolio,
            cfg.controllers,
            cfg.training.seed + 29,
        )
        final_results[result.metadata.name] = result
        extra_tables["pareto_filtered_ensemble_trials"] = trials
        extra_tables["pareto_filtered_ensemble_spec"] = spec

    if "signal_moe_gate_validated" in cfg.enabled_methods:
        try:
            result, trials, spec, scores = run_signal_moe_validated(
                score_tables,
                splits.valid,
                splits.test,
                split_returns["test"],
                registry.require("signal_moe_gate_validated"),
                cfg.portfolio,
                cfg.controllers,
                cfg.training.seed + 37,
            )
            final_results[result.metadata.name] = result
            extra_tables["signal_moe_validated_trials"] = trials
            extra_tables["signal_moe_validated_spec"] = spec
            extra_tables["signal_moe_test_scores"] = scores
        except ValueError as exc:
            LOGGER.warning("Skipping signal MoE controller: %s", exc)

    if "controller_signal_moe_aggressive_validated" in cfg.enabled_methods:
        try:
            result, trials, spec, scores = run_signal_moe_aggressive_validated(
                score_tables,
                splits.valid,
                splits.test,
                split_returns["test"],
                registry.require("controller_signal_moe_aggressive_validated"),
                cfg.portfolio,
                cfg.controllers,
                cfg.training.seed + 41,
            )
            final_results[result.metadata.name] = result
            extra_tables["signal_moe_aggressive_validated_trials"] = trials
            extra_tables["signal_moe_aggressive_validated_spec"] = spec
            extra_tables["signal_moe_aggressive_test_scores"] = scores
        except ValueError as exc:
            LOGGER.warning("Skipping aggressive signal MoE controller: %s", exc)

    if "controller_best_validation_agent" in cfg.enabled_methods:
        result, spec = run_best_validation_agent(
            valid_agent_returns,
            weights_all,
            split_returns["test"],
            registry.require("controller_best_validation_agent"),
            cfg.portfolio,
        )
        final_results[result.metadata.name] = result
        extra_tables["best_validation_agent_spec"] = spec

    if "controller_mas_champion_plus_return_validated" in cfg.enabled_methods:
        result, trials, spec = run_champion_plus_validated(
            valid_agent_returns,
            weights_all,
            split_returns["test"],
            registry.require("controller_mas_champion_plus_return_validated"),
            cfg.portfolio,
            cfg.controllers,
            cfg.training.seed + 43,
            mode="return",
        )
        final_results[result.metadata.name] = result
        extra_tables["champion_plus_return_trials"] = trials
        extra_tables["champion_plus_return_spec"] = spec

    if "controller_mas_champion_plus_stability_validated" in cfg.enabled_methods:
        result, trials, spec = run_champion_plus_validated(
            valid_agent_returns,
            weights_all,
            split_returns["test"],
            registry.require("controller_mas_champion_plus_stability_validated"),
            cfg.portfolio,
            cfg.controllers,
            cfg.training.seed + 47,
            mode="stability",
        )
        final_results[result.metadata.name] = result
        extra_tables["champion_plus_stability_trials"] = trials
        extra_tables["champion_plus_stability_spec"] = spec

    if "controller_mas_smoothed_champion_validated" in cfg.enabled_methods:
        result, spec = run_smoothed_champion_validated(
            valid_agent_returns,
            split_returns["valid"],
            weights_all,
            split_returns["test"],
            registry.require("controller_mas_smoothed_champion_validated"),
            cfg.portfolio,
            cfg.controllers,
        )
        final_results[result.metadata.name] = result
        extra_tables["smoothed_champion_spec"] = spec

    if "controller_online_hedge_ml_only" in cfg.enabled_methods:
        try:
            result, spec, allocations = run_online_hedge_ml_only(
                valid_agent_returns,
                test_agent_returns,
                weights_all,
                split_returns["test"],
                registry.require("controller_online_hedge_ml_only"),
                cfg.portfolio,
                cfg.controllers,
            )
            final_results[result.metadata.name] = result
            extra_tables["online_hedge_ml_only_spec"] = spec
            extra_tables["online_hedge_ml_only_allocations"] = allocations
        except ValueError as exc:
            LOGGER.warning("Skipping online Hedge ML-only controller: %s", exc)

    if "utility_meta_controller" in cfg.enabled_methods:
        result, allocations, dataset, spec = run_utility_meta_controller(
            train_agent_returns.reset_index(drop=True),
            valid_agent_returns.reset_index(drop=True),
            test_agent_returns.reset_index(drop=True),
            weights_all,
            split_returns["test"],
            registry.require("utility_meta_controller"),
            cfg.portfolio,
            cfg.controllers,
            cfg.training.seed + 31,
        )
        final_results[result.metadata.name] = result
        extra_tables["utility_meta_allocations"] = allocations
        extra_tables["utility_meta_dataset"] = dataset
        extra_tables["utility_meta_spec"] = spec

    if "regime_specialized_validated" in cfg.enabled_methods:
        regimes = detect_simple_regime(table)
        valid_regimes = regimes[regimes["date"].isin(pd.to_datetime(splits.valid["date"]).unique())]
        test_regimes = regimes[regimes["date"].isin(pd.to_datetime(splits.test["date"]).unique())]
        result, selected = run_regime_specialized_validated(
            base_results["valid"],
            valid_regimes,
            weights_all,
            split_returns["test"],
            test_regimes,
            registry.require("regime_specialized_validated"),
            cfg.portfolio,
        )
        final_results[result.metadata.name] = result
        extra_tables["regime_selected_blends"] = selected
        extra_tables["regime_timeline"] = regimes

    if "marl_idqn_policy" in cfg.enabled_methods:
        try:
            from mas_stock_agents.ml.controllers.marl import train_marl_idqn_controller

            result, by_seed, action_dist, rewards = train_marl_idqn_controller(
                train_agent_returns.reset_index(drop=True),
                valid_agent_returns.reset_index(drop=True),
                test_agent_returns.reset_index(drop=True),
                weights_all,
                split_returns["test"],
                registry.require("marl_idqn_policy"),
                cfg.portfolio,
                cfg.controllers,
            )
            final_results[result.metadata.name] = result
            extra_tables["marl_results_by_seed"] = by_seed
            extra_tables["marl_action_distribution"] = action_dist
            extra_tables["marl_reward_decomposition"] = rewards
        except RuntimeError as exc:
            LOGGER.warning("Skipping MARL controller: %s", exc)

    if cfg.diagnostics.expost_policy_blend_enabled or cfg.diagnostics.oracle_enabled:
        diagnostic = run_diagnostic_upper_bounds(
            base_results["test"],
            weights_all,
            split_returns["test"],
            registry.require("expost_policy_blend_diagnostic"),
            registry.require("upper_bound_best_expert_diagnostic"),
            cfg.portfolio,
            cfg.controllers,
            cfg.training.seed + 101,
        )
        for name, result in diagnostic.items():
            if (name == "expost_policy_blend_diagnostic" and cfg.diagnostics.expost_policy_blend_enabled) or (
                name == "upper_bound_best_expert_diagnostic" and cfg.diagnostics.oracle_enabled
            ):
                final_results[name] = result

    ranking_metrics = []
    if score_tables and cfg.ranking.enabled:
        from mas_stock_agents.ml.datasets import daily_rank_metrics

        for name, scores in score_tables.items():
            local = daily_rank_metrics(scores, splits.test, k=cfg.portfolio.top_k)
            if not local.empty:
                local["method"] = name
                ranking_metrics.append(local)
    extra_tables["ranking_agent_metrics"] = pd.concat(ranking_metrics, ignore_index=True) if ranking_metrics else pd.DataFrame()
    if cfg.reporting.save_daily_scores and score_tables and cfg.ranking.enabled:
        extra_tables["daily_model_scores"] = pd.concat(
            [scores.assign(method=name) for name, scores in score_tables.items()],
            ignore_index=True,
        )

    save_run_outputs(run_dir, cfg, final_results, extra_tables)
    LOGGER.info("Finished experiment with %d methods", len(final_results))
    return RunSummary(
        run_dir=run_dir,
        metrics_path=run_dir / "tables" / "main_leaderboard_clean.csv",
        curves_path=run_dir / "curves" / "nav_curves.csv",
        n_methods=len(final_results),
        n_train_rows=len(splits.train),
        n_valid_rows=len(splits.valid),
        n_test_rows=len(splits.test),
    )


def _build_method_weights(
    table: pd.DataFrame,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    feature_cols: list[str],
    symbols: list[str],
    cfg: ExperimentConfig,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    LOGGER.info("Building rule-based agents")
    weights = build_rule_based_weights(table, symbols, cfg.portfolio)
    LOGGER.info("Training supervised agents")
    ret_wide = returns_wide(table)
    scores = build_supervised_scores(train, table, feature_cols, cfg.training, cfg.enabled_methods)
    scores.update(build_specialized_scores(train, table, feature_cols, cfg.training, cfg.enabled_methods))
    if cfg.ranking.enabled and set(cfg.enabled_methods).intersection(NEURAL_RANKING_METHODS):
        LOGGER.info("Training neural ranking agents")
        from mas_stock_agents.ml.agents.neural import build_neural_ranker_scores

        scores.update(
            build_neural_ranker_scores(train, valid, table, feature_cols, symbols, cfg.ranking, cfg.training, cfg.enabled_methods, ret_wide)
        )
    else:
        LOGGER.info("Skipping neural ranking agents")
    if "graph_identity_heuristic_rank_21d" in cfg.enabled_methods:
        from mas_stock_agents.ml.agents.graph_temporal import identity_graph_scores

        scores["graph_identity_heuristic_rank_21d"] = identity_graph_scores(table)
    if "graph_corr_heuristic_rank_21d" in cfg.enabled_methods:
        from mas_stock_agents.ml.agents.graph_temporal import rolling_corr_graph_scores

        scores["graph_corr_heuristic_rank_21d"] = rolling_corr_graph_scores(table, ret_wide)
    for name, scored in scores.items():
        if name not in cfg.enabled_methods:
            continue
        weights[name] = weights_from_scores(
            scored,
            scored["score"].to_numpy(dtype=float),
            top_k=cfg.portfolio.top_k,
            max_weight=cfg.portfolio.max_weight,
            temperature=cfg.portfolio.allocation_temperature,
        )
    filtered_scores = {name: score for name, score in scores.items() if name in cfg.enabled_methods}
    return weights, filtered_scores
