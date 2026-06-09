from __future__ import annotations

from dataclasses import dataclass

from mas_stock_agents.ml.config import MethodMetadata, ResultType


@dataclass(frozen=True)
class MethodRegistry:
    methods: dict[str, MethodMetadata]

    def require(self, name: str) -> MethodMetadata:
        try:
            return self.methods[name]
        except KeyError as exc:
            raise KeyError(f"Method is not registered: {name}") from exc

    def clean_names(self) -> list[str]:
        blocked = {ResultType.DIAGNOSTIC_UPPER_BOUND, ResultType.ORACLE}
        return [name for name, item in self.methods.items() if item.result_type not in blocked and not item.uses_test_for_selection]


def default_registry() -> MethodRegistry:
    rows = [
        MethodMetadata("equal_weight", ResultType.BASELINE, "fixed rule", False),
        MethodMetadata("buy_and_hold_market_proxy", ResultType.BASELINE, "fixed market proxy", False),
        MethodMetadata("momentum", ResultType.BASELINE, "fixed rule", False),
        MethodMetadata("low_volatility", ResultType.BASELINE, "fixed rule", False),
        MethodMetadata("defensive_rule", ResultType.BASELINE, "fixed rule with cash-aware risk scaling", False),
        MethodMetadata("drawdown_recovery", ResultType.BASELINE, "fixed rule", False),
        MethodMetadata("supervised_ridge", ResultType.SUPERVISED, "trained on train split only", False),
        MethodMetadata("supervised_elastic_net", ResultType.SUPERVISED, "trained on train split only", False),
        MethodMetadata("mh_ridge_1d", ResultType.SUPERVISED, "multi-horizon ridge trained on train split only", False),
        MethodMetadata("mh_ridge_5d", ResultType.SUPERVISED, "multi-horizon ridge trained on train split only", False),
        MethodMetadata("mh_ridge_21d", ResultType.SUPERVISED, "multi-horizon ridge trained on train split only", False),
        MethodMetadata("mh_elastic_net_1d", ResultType.SUPERVISED, "multi-horizon elastic net trained on train split only", False),
        MethodMetadata("mh_elastic_net_5d", ResultType.SUPERVISED, "multi-horizon elastic net trained on train split only", False),
        MethodMetadata("mh_elastic_net_21d", ResultType.SUPERVISED, "multi-horizon elastic net trained on train split only", False),
        MethodMetadata("hist_gradient_boosting", ResultType.SUPERVISED, "tree boosting model trained on train split only", False),
        MethodMetadata("random_forest", ResultType.SUPERVISED, "random forest model trained on train split only", False),
        MethodMetadata("extra_trees", ResultType.SUPERVISED, "extra trees model trained on train split only", False),
        MethodMetadata("supervised_mlp", ResultType.SUPERVISED, "feed-forward MLP regressor trained on train split only", False),
        MethodMetadata("residual_alpha_rank_21d", ResultType.SUPERVISED, "residual alpha model trained on train split only", False),
        MethodMetadata(
            "volatility_adjusted_rank_21d", ResultType.SUPERVISED, "risk-adjusted target model trained on train split only", False
        ),
        MethodMetadata(
            "downside_safe_rank_21d", ResultType.SUPERVISED, "downside-penalized target model trained on train split only", False
        ),
        MethodMetadata("mean_reversion_5d", ResultType.BASELINE, "short-horizon reversal expert", False),
        MethodMetadata("trend_rank_63d", ResultType.BASELINE, "long-horizon trend expert", False),
        MethodMetadata("sharpe_rank_21d", ResultType.BASELINE, "risk-adjusted trend expert", False),
        MethodMetadata("tabular_mlp_rank_21d", ResultType.SUPERVISED, "date-grouped ranking model selected on validation", False),
        MethodMetadata("tabular_mlp_rank_multihorizon", ResultType.SUPERVISED, "date-grouped multi-horizon ranking model", False),
        MethodMetadata("temporal_transformer_rank_21d", ResultType.SUPERVISED, "sequence ranking model selected on validation", False),
        MethodMetadata("temporal_transformer_rank_multihorizon", ResultType.SUPERVISED, "multi-horizon sequence ranking model", False),
        MethodMetadata("graph_temporal_rank_21d_identity", ResultType.SUPERVISED, "graph ranking ablation with identity adjacency", False),
        MethodMetadata(
            "graph_temporal_rank_21d_corr", ResultType.SUPERVISED, "graph ranking with past rolling correlation adjacency", False
        ),
        MethodMetadata("graph_identity_heuristic_rank_21d", ResultType.BASELINE, "past-only graph-style heuristic", False),
        MethodMetadata("graph_corr_heuristic_rank_21d", ResultType.BASELINE, "past rolling correlation heuristic", False),
        MethodMetadata("static_validation_weighted_blend", ResultType.VALIDATION_SELECTED, "weights selected on validation split", False),
        MethodMetadata(
            "random_simplex_policy_validated", ResultType.VALIDATION_SELECTED, "random simplex search on validation split", False
        ),
        MethodMetadata("random_simplex_policy_walk_forward", ResultType.WALK_FORWARD, "past-only walk-forward policy search", False),
        MethodMetadata(
            "diversity_aware_dominance_validated",
            ResultType.VALIDATION_SELECTED,
            "validation blend search with agent correlation penalty",
            False,
        ),
        MethodMetadata(
            "pareto_filtered_ensemble_validated",
            ResultType.VALIDATION_SELECTED,
            "Pareto-filtered validation blend search",
            False,
        ),
        MethodMetadata(
            "signal_moe_gate_validated",
            ResultType.VALIDATION_SELECTED,
            "validation-selected mixture over asset score signals",
            False,
        ),
        MethodMetadata(
            "controller_signal_moe_aggressive_validated",
            ResultType.VALIDATION_SELECTED,
            "return-seeking validation-selected mixture over asset score signals",
            False,
        ),
        MethodMetadata(
            "controller_best_validation_agent",
            ResultType.VALIDATION_SELECTED,
            "single agent selected on validation and frozen on test",
            False,
        ),
        MethodMetadata(
            "controller_mas_champion_plus_return_validated",
            ResultType.VALIDATION_SELECTED,
            "champion-centered validation blend optimized for return",
            False,
        ),
        MethodMetadata(
            "controller_mas_champion_plus_stability_validated",
            ResultType.VALIDATION_SELECTED,
            "champion-centered validation blend optimized for stability",
            False,
        ),
        MethodMetadata(
            "controller_mas_smoothed_champion_validated",
            ResultType.VALIDATION_SELECTED,
            "validation-selected champion with turnover smoothing",
            False,
        ),
        MethodMetadata(
            "controller_online_hedge_ml_only",
            ResultType.WALK_FORWARD,
            "online Hedge allocation over ML agents with eta selected on validation",
            False,
        ),
        MethodMetadata(
            "utility_meta_controller",
            ResultType.VALIDATION_SELECTED,
            "agent-memory utility model selected on validation split",
            False,
        ),
        MethodMetadata(
            "regime_specialized_validated", ResultType.VALIDATION_SELECTED, "per-regime blend selected on validation split", False
        ),
        MethodMetadata(
            "marl_idqn_policy",
            ResultType.VALIDATION_SELECTED,
            "IDQN allocation controller trained on train and selected on validation",
            False,
        ),
        MethodMetadata("expost_policy_blend_diagnostic", ResultType.DIAGNOSTIC_UPPER_BOUND, "test-period ex-post blend search", True),
        MethodMetadata("upper_bound_best_expert_diagnostic", ResultType.ORACLE, "test-period best expert selection", True),
    ]
    return MethodRegistry({row.name: row for row in rows})
