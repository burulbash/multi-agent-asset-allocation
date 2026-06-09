from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from mas_stock_agents.ml.config import ExperimentConfig, load_config
from mas_stock_agents.ml.experiment import run_experiment
from mas_stock_agents.utils.paths import resolve_project_path


def run_ablation_suite(config_path: str | Path = "configs/ablation.yaml", output_dir: str | Path | None = None) -> Path:
    base = load_config(config_path)
    suite_root = resolve_project_path(output_dir or Path(base.output_dir) / f"{base.run_name or 'ablation'}_suite")
    suite_root.mkdir(parents=True, exist_ok=True)

    variants = _variants(base, suite_root)
    summary_frames = []
    cost_frames = []
    for label, cfg in variants:
        run_summary = run_experiment(cfg)
        table = pd.read_csv(run_summary.run_dir / "tables" / "main_leaderboard_clean.csv")
        table["ablation"] = label
        summary_frames.append(table)
        if label.startswith("cost_"):
            cost_frames.append(table)

    tables_dir = suite_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    if summary_frames:
        pd.concat(summary_frames, ignore_index=True).to_csv(tables_dir / "ablation_results.csv", index=False)
    if cost_frames:
        pd.concat(cost_frames, ignore_index=True).to_csv(tables_dir / "transaction_cost_sensitivity.csv", index=False)
    return suite_root


def _with_run(base: ExperimentConfig, suite_root: Path, name: str) -> ExperimentConfig:
    return replace(base, output_dir=str(suite_root), run_name=name)


def _variants(base: ExperimentConfig, suite_root: Path) -> list[tuple[str, ExperimentConfig]]:
    variants: list[tuple[str, ExperimentConfig]] = [("base", _with_run(base, suite_root, "base"))]
    variants.append(
        (
            "no_symbol_dummies",
            replace(_with_run(base, suite_root, "no_symbol_dummies"), features=replace(base.features, include_symbol_dummies=False)),
        )
    )
    for cost in [0.0, 5.0, 10.0, 25.0]:
        variants.append(
            (
                f"cost_{int(cost)}bps",
                replace(_with_run(base, suite_root, f"cost_{int(cost)}bps"), portfolio=replace(base.portfolio, transaction_cost_bps=cost)),
            )
        )
    if "graph_temporal_rank_21d_identity" in base.enabled_methods and "graph_temporal_rank_21d_corr" in base.enabled_methods:
        variants.append(
            (
                "graph_identity_only",
                replace(
                    _with_run(base, suite_root, "graph_identity_only"),
                    enabled_methods=[m for m in base.enabled_methods if m != "graph_temporal_rank_21d_corr"],
                ),
            )
        )
        variants.append(
            (
                "graph_corr_only",
                replace(
                    _with_run(base, suite_root, "graph_corr_only"),
                    enabled_methods=[m for m in base.enabled_methods if m != "graph_temporal_rank_21d_identity"],
                ),
            )
        )
    return variants


def main() -> None:
    run_ablation_suite()


if __name__ == "__main__":
    main()
