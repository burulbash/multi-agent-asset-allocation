from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from .config import PortfolioExperimentConfig


SUMMARY_METRICS = [
    "total_return",
    "cagr",
    "volatility",
    "downside_volatility",
    "sharpe",
    "sortino",
    "calmar",
    "max_drawdown",
    "var_95",
    "cvar_95",
    "turnover",
    "rebalance_count",
    "avg_cost",
    "hit_rate",
    "profit_factor",
]

HIGHER_IS_BETTER = {"total_return", "cagr", "sharpe", "sortino", "calmar", "hit_rate", "profit_factor"}
LOWER_IS_BETTER = {"volatility", "downside_volatility", "max_drawdown", "var_95", "cvar_95", "turnover", "avg_cost"}


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _list_split_dirs(run_dir: Path) -> List[Path]:
    splits = [p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("split_")]
    splits.sort(key=lambda p: p.name)
    return splits


def _discover_tags(run_dir: Path) -> List[str]:
    tags: set[str] = set()
    for split_dir in _list_split_dirs(run_dir):
        for p in split_dir.glob("curves__*.csv"):
            tags.add(p.stem.replace("curves__", "", 1))
    return sorted(tags)


def _tag_to_strategy_seed(tag: str) -> tuple[str, int]:
    if "__seed" not in tag:
        return tag, 0
    strat, seed_s = tag.rsplit("__seed", 1)
    return strat, int(seed_s)


def _load_stitched_curves(run_dir: Path, tag: str) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    for split_dir in _list_split_dirs(run_dir):
        p = split_dir / f"curves__{tag}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["date"] = pd.to_datetime(df["date"])
        df["split"] = split_dir.name
        parts.append(df[["date", "equity", "net_ret", "turnover", "cost", "split"]].copy())
    if not parts:
        raise FileNotFoundError(f"No curve files found for tag={tag}")
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(subset=["date"]).sort_values("date")
    gross_ret = out["net_ret"].to_numpy(dtype=float) + out["cost"].to_numpy(dtype=float)
    out["gross_ret"] = gross_ret
    return out


def _stitched_series_from_df(df: pd.DataFrame) -> pd.DataFrame:
    net_ret = df["net_ret"].to_numpy(dtype=float)
    equity = np.cumprod(1.0 + net_ret)
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1.0
    out = pd.DataFrame({"date": pd.to_datetime(df["date"]), "equity": equity, "drawdown": drawdown, "net_ret": net_ret})
    return out


def _bootstrap_ci(values: Sequence[float], rng: np.random.Generator, n_boot: int = 1000, confidence: float = 0.95) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 0.0
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    samples = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(samples, alpha))
    hi = float(np.quantile(samples, 1.0 - alpha))
    return lo, hi


def _aggregate_strategy_table(df_summary_all: pd.DataFrame, cfg: PortfolioExperimentConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.analysis.bootstrap_seed)
    split_level = df_summary_all.groupby(["strategy", "split"], as_index=False)[SUMMARY_METRICS].mean(numeric_only=True)
    rows: List[Dict[str, Any]] = []
    for strategy, g in split_level.groupby("strategy"):
        row: Dict[str, Any] = {
            "strategy": strategy,
            "n_splits": int(g["split"].nunique()),
            "n_units": int(len(g)),
        }
        for metric in SUMMARY_METRICS:
            vals = g[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(vals)) if len(vals) else 0.0
            row[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{metric}_median"] = float(np.median(vals)) if len(vals) else 0.0
            lo, hi = _bootstrap_ci(vals, rng=rng, n_boot=cfg.analysis.bootstrap_samples, confidence=cfg.analysis.bootstrap_confidence)
            row[f"{metric}_ci_lo"] = lo
            row[f"{metric}_ci_hi"] = hi
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["sharpe_mean", "cagr_mean"], ascending=[False, False]).reset_index(drop=True)


def _build_rankings(strategy_table: pd.DataFrame) -> pd.DataFrame:
    df = strategy_table.copy()
    metrics = [
        "cagr_mean",
        "sharpe_mean",
        "sortino_mean",
        "calmar_mean",
        "max_drawdown_mean",
        "volatility_mean",
        "cvar_95_mean",
        "turnover_mean",
    ]
    for metric in metrics:
        asc = metric.replace("_mean", "") in LOWER_IS_BETTER
        df[f"rank_{metric}"] = df[metric].rank(ascending=asc, method="dense")
    rank_cols = [c for c in df.columns if c.startswith("rank_")]
    df["composite_rank_score"] = df[rank_cols].mean(axis=1)
    df = df.sort_values(["composite_rank_score", "sharpe_mean", "cagr_mean"], ascending=[True, False, False]).reset_index(drop=True)
    df["composite_rank"] = np.arange(1, len(df) + 1)
    return df


def _pairwise_vs_benchmark(df_summary_all: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    split_level = df_summary_all.groupby(["strategy", "split"], as_index=False)[SUMMARY_METRICS].mean(numeric_only=True)
    bench = split_level[split_level["strategy"] == benchmark].set_index("split")
    rows: List[Dict[str, Any]] = []
    for strategy, g in split_level.groupby("strategy"):
        if strategy == benchmark:
            continue
        joined = g.set_index("split").join(bench, lsuffix="_x", rsuffix="_bench", how="inner")
        if joined.empty:
            continue
        row = {"strategy": strategy, "benchmark": benchmark, "n_common_splits": int(len(joined))}
        for metric in ["cagr", "sharpe", "max_drawdown", "cvar_95", "turnover"]:
            diff = joined[f"{metric}_x"] - joined[f"{metric}_bench"]
            row[f"delta_{metric}_mean"] = float(diff.mean())
            row[f"delta_{metric}_median"] = float(diff.median())
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["delta_sharpe_mean", "delta_cagr_mean"], ascending=[False, False]).reset_index(drop=True)


def _committee_ablation(strategy_table: pd.DataFrame, cfg: PortfolioExperimentConfig) -> pd.DataFrame:
    focus = [s for s in cfg.analysis.committee_focus if s in strategy_table["strategy"].tolist()]
    cols = [
        "strategy",
        "cagr_mean",
        "volatility_mean",
        "sharpe_mean",
        "sortino_mean",
        "calmar_mean",
        "max_drawdown_mean",
        "cvar_95_mean",
        "turnover_mean",
        "rebalance_count_mean",
    ]
    out = strategy_table.loc[strategy_table["strategy"].isin(focus), cols].copy()
    if out.empty:
        return out
    return out.sort_values(["sharpe_mean", "cagr_mean"], ascending=[False, False]).reset_index(drop=True)


def _cost_sweep(run_dir: Path, cfg: PortfolioExperimentConfig) -> pd.DataFrame:
    tags = _discover_tags(run_dir)
    tag_map = {_tag_to_strategy_seed(tag): tag for tag in tags}
    rows: List[Dict[str, Any]] = []
    for strategy in cfg.analysis.cost_sweep_strategies:
        for seed in cfg.seeds:
            tag = tag_map.get((strategy, seed))
            if not tag:
                continue
            df = _load_stitched_curves(run_dir, tag)
            gross = df["gross_ret"].to_numpy(dtype=float)
            turnover = df["turnover"].to_numpy(dtype=float)
            for bps in cfg.analysis.cost_sweep_bps:
                net = gross - float(bps) / 10000.0 * turnover
                equity = np.cumprod(1.0 + net)
                peak = np.maximum.accumulate(equity)
                drawdown = equity / peak - 1.0
                years = max((len(equity) - 1) / 252.0, 1e-9)
                cagr = float(equity[-1] ** (1.0 / years) - 1.0) if len(equity) > 1 else 0.0
                vol = float(np.std(net, ddof=1) * np.sqrt(252.0)) if len(net) > 1 else 0.0
                sharpe = float(np.mean(net) / np.std(net, ddof=1) * np.sqrt(252.0)) if len(net) > 1 and np.std(net, ddof=1) > 0 else 0.0
                rows.append(
                    {
                        "strategy": strategy,
                        "seed": seed,
                        "cost_bps": float(bps),
                        "total_return": float(equity[-1] - 1.0) if len(equity) else 0.0,
                        "cagr": cagr,
                        "volatility": vol,
                        "sharpe": sharpe,
                        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.groupby(["strategy", "cost_bps"], as_index=False).agg({"total_return": "mean", "cagr": "mean", "volatility": "mean", "sharpe": "mean", "max_drawdown": "mean"})


def _read_committee_diag_files(run_dir: Path) -> Dict[str, pd.DataFrame]:
    combined: Dict[str, List[pd.DataFrame]] = {}
    for split_dir in _list_split_dirs(run_dir):
        for p in split_dir.glob("committee_weights__*.csv"):
            tag = p.stem.replace("committee_weights__", "", 1)
            df = pd.read_csv(p)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
            df["tag"] = tag
            combined.setdefault(tag, []).append(df)
    out: Dict[str, pd.DataFrame] = {}
    for tag, parts in combined.items():
        df = pd.concat(parts, ignore_index=True)
        if "date" in df.columns:
            df = df.drop_duplicates(subset=["date"]).sort_values("date")
        out[tag] = df
    return out


def _plot_equity_and_drawdown(run_dir: Path, plots_dir: Path, strategies: Sequence[str], seeds: Sequence[int]) -> None:
    import matplotlib.pyplot as plt

    tags = _discover_tags(run_dir)
    tag_map = {_tag_to_strategy_seed(tag): tag for tag in tags}

    stitched: Dict[str, List[pd.DataFrame]] = {s: [] for s in strategies}
    for strategy in strategies:
        for seed in seeds:
            tag = tag_map.get((strategy, seed))
            if not tag:
                continue
            stitched[strategy].append(_stitched_series_from_df(_load_stitched_curves(run_dir, tag)))

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    for strategy, series_list in stitched.items():
        if not series_list:
            continue
        merged = pd.concat([df.set_index("date")[["equity"]].rename(columns={"equity": f"eq_{i}"}) for i, df in enumerate(series_list)], axis=1)
        mean_eq = merged.mean(axis=1)
        ax.plot(mean_eq.index, mean_eq.values, label=strategy)
    ax.set_title("Walk-forward stitched equity (mean across seeds)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (start=1.0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "equity_stitched.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    for strategy, series_list in stitched.items():
        if not series_list:
            continue
        merged = pd.concat([df.set_index("date")[["drawdown"]].rename(columns={"drawdown": f"dd_{i}"}) for i, df in enumerate(series_list)], axis=1)
        mean_dd = merged.mean(axis=1)
        ax.plot(mean_dd.index, mean_dd.values, label=strategy)
    ax.set_title("Walk-forward stitched drawdown (mean across seeds)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "drawdown_stitched.png", dpi=150)
    plt.close(fig)


def _plot_boxplots(summary_all: pd.DataFrame, plots_dir: Path, strategies: Sequence[str]) -> None:
    import matplotlib.pyplot as plt

    for metric, title in [
        ("sharpe", "Sharpe distribution across split × seed runs"),
        ("cagr", "CAGR distribution across split × seed runs"),
        ("max_drawdown", "Max drawdown distribution across split × seed runs"),
        ("turnover", "Turnover distribution across split × seed runs"),
        ("cvar_95", "CVaR(95%) distribution across split × seed runs"),
    ]:
        fig = plt.figure(figsize=(max(10, len(strategies) * 0.8), 5))
        ax = fig.add_subplot(111)
        data: List[np.ndarray] = []
        labels: List[str] = []
        for strategy in strategies:
            vals = summary_all.loc[summary_all["strategy"] == strategy, metric].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            data.append(vals)
            labels.append(strategy)
        if not data:
            plt.close(fig)
            continue
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", labelrotation=35)
        fig.tight_layout()
        fig.savefig(plots_dir / f"boxplot_{metric}.png", dpi=150)
        plt.close(fig)


def _plot_scatter_and_rankings(strategy_table: pd.DataFrame, rankings: pd.DataFrame, plots_dir: Path) -> None:
    import matplotlib.pyplot as plt

    if strategy_table.empty:
        return

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    ax.scatter(strategy_table["volatility_mean"], strategy_table["cagr_mean"])
    for _, row in strategy_table.iterrows():
        ax.annotate(row["strategy"], (row["volatility_mean"], row["cagr_mean"]), fontsize=8)
    ax.set_title("Strategy map: CAGR vs volatility")
    ax.set_xlabel("Volatility")
    ax.set_ylabel("CAGR")
    fig.tight_layout()
    fig.savefig(plots_dir / "scatter_cagr_vs_volatility.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    ax.scatter(strategy_table["max_drawdown_mean"], strategy_table["sharpe_mean"])
    for _, row in strategy_table.iterrows():
        ax.annotate(row["strategy"], (row["max_drawdown_mean"], row["sharpe_mean"]), fontsize=8)
    ax.set_title("Strategy map: Sharpe vs max drawdown")
    ax.set_xlabel("Max drawdown")
    ax.set_ylabel("Sharpe")
    fig.tight_layout()
    fig.savefig(plots_dir / "scatter_sharpe_vs_drawdown.png", dpi=150)
    plt.close(fig)

    top = rankings.sort_values("composite_rank").head(min(10, len(rankings)))
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111)
    ax.barh(top["strategy"], top["composite_rank_score"])
    ax.set_title("Composite ranking score (lower is better)")
    ax.set_xlabel("Average metric rank")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(plots_dir / "leaderboard_composite_rank.png", dpi=150)
    plt.close(fig)


def _plot_committee_ablation(ablation: pd.DataFrame, plots_dir: Path) -> None:
    import matplotlib.pyplot as plt

    if ablation.empty:
        return
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111)
    x = np.arange(len(ablation))
    ax.bar(x - 0.2, ablation["cagr_mean"], width=0.4, label="CAGR")
    ax.bar(x + 0.2, ablation["sharpe_mean"], width=0.4, label="Sharpe")
    ax.set_xticks(x)
    ax.set_xticklabels(ablation["strategy"], rotation=35, ha="right")
    ax.set_title("Committee-focused comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "committee_ablation_overview.png", dpi=150)
    plt.close(fig)


def _plot_cost_sweep(cost_sweep: pd.DataFrame, plots_dir: Path) -> None:
    import matplotlib.pyplot as plt

    if cost_sweep.empty:
        return
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111)
    for strategy, g in cost_sweep.groupby("strategy"):
        g = g.sort_values("cost_bps")
        ax.plot(g["cost_bps"], g["cagr"], marker="o", label=strategy)
    ax.set_title("Transaction-cost sensitivity (CAGR)")
    ax.set_xlabel("Cost (bps)")
    ax.set_ylabel("CAGR")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "cost_sweep_cagr.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111)
    for strategy, g in cost_sweep.groupby("strategy"):
        g = g.sort_values("cost_bps")
        ax.plot(g["cost_bps"], g["max_drawdown"], marker="o", label=strategy)
    ax.set_title("Transaction-cost sensitivity (max drawdown)")
    ax.set_xlabel("Cost (bps)")
    ax.set_ylabel("Max drawdown")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "cost_sweep_drawdown.png", dpi=150)
    plt.close(fig)


def _plot_committee_weights(run_dir: Path, plots_dir: Path) -> None:
    import matplotlib.pyplot as plt

    diag = _read_committee_diag_files(run_dir)
    for tag, df in diag.items():
        cols = [c for c in df.columns if c not in {"date", "tag"}]
        if "date" not in df.columns or not cols:
            continue
        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(111)
        ax.stackplot(df["date"], [df[c].to_numpy(dtype=float) for c in cols], labels=cols)
        ax.set_title(f"Committee expert weights over time | {tag}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Weight")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(plots_dir / f"committee_weights__{tag}.png", dpi=150)
        plt.close(fig)


def _default_plot_strategies(strategy_table: pd.DataFrame, cfg: PortfolioExperimentConfig) -> List[str]:
    if cfg.analysis.top_plot_strategies:
        requested = [s for s in cfg.analysis.top_plot_strategies if s in strategy_table["strategy"].tolist()]
        if requested:
            return requested
    preferred = [
        "committee_learned_attention",
        "committee_dynamic",
        "committee_static",
        "buy_hold_spy",
        "equal_weight",
        "risk_parity",
        "sixty_forty",
        "expert_low_vol",
        "expert_momentum",
        "expert_bond_tilt",
    ]
    available = set(strategy_table["strategy"].tolist())
    out = [s for s in preferred if s in available]
    if out:
        return out[:8]
    return strategy_table.sort_values(["sharpe_mean", "cagr_mean"], ascending=[False, False])["strategy"].head(8).tolist()


def generate_research_pack(run_dir: Path | str, cfg: PortfolioExperimentConfig) -> Dict[str, str]:
    run_dir = Path(run_dir)
    plots_dir = _ensure_dir(run_dir / "plots")
    report_dir = _ensure_dir(run_dir / "report")

    summary_all = pd.read_csv(run_dir / "summary_all.csv")
    strategy_table = _aggregate_strategy_table(summary_all, cfg)
    rankings = _build_rankings(strategy_table)
    pairwise = _pairwise_vs_benchmark(summary_all, cfg.analysis.pairwise_benchmark)
    ablation = _committee_ablation(strategy_table, cfg)
    cost_sweep = _cost_sweep(run_dir, cfg)

    strategy_table.to_csv(report_dir / "strategy_summary_enriched.csv", index=False)
    rankings.to_csv(report_dir / "strategy_rankings.csv", index=False)
    pairwise.to_csv(report_dir / "pairwise_vs_benchmark.csv", index=False)
    ablation.to_csv(report_dir / "committee_ablation.csv", index=False)
    cost_sweep.to_csv(report_dir / "cost_sweep_summary.csv", index=False)

    plot_strategies = _default_plot_strategies(strategy_table, cfg)
    _plot_equity_and_drawdown(run_dir, plots_dir, plot_strategies, cfg.seeds)
    _plot_boxplots(summary_all, plots_dir, plot_strategies)
    _plot_scatter_and_rankings(strategy_table, rankings, plots_dir)
    _plot_committee_ablation(ablation, plots_dir)
    _plot_cost_sweep(cost_sweep, plots_dir)
    _plot_committee_weights(run_dir, plots_dir)

    best_strategy = rankings.iloc[0]["strategy"] if not rankings.empty else None
    benchmark_row = None
    if not strategy_table.empty and cfg.analysis.pairwise_benchmark in strategy_table["strategy"].tolist():
        benchmark_row = strategy_table.loc[strategy_table["strategy"] == cfg.analysis.pairwise_benchmark].iloc[0].to_dict()

    summary_payload = {
        "run_dir": str(run_dir),
        "evaluation_mode": "rolling_out_of_sample_walk_forward",
        "train_window_usage": "train windows are used only for calibration of trainable strategies (e.g. committee_dynamic prior weighting, committee_learned_attention). Fixed rule-based baselines remain parameter-free.",
        "strategies": strategy_table["strategy"].tolist(),
        "best_composite_strategy": best_strategy,
        "benchmark": cfg.analysis.pairwise_benchmark,
        "top3_by_composite_rank": rankings[["strategy", "composite_rank", "composite_rank_score"]].head(3).to_dict(orient="records") if not rankings.empty else [],
        "plots": sorted([p.name for p in plots_dir.glob("*.png")]),
        "tables": sorted([p.name for p in report_dir.glob("*.csv")]),
        "config": asdict(cfg),
    }
    _write_json(report_dir / "report_summary.json", summary_payload)

    lines = [
        "# Portfolio research pack summary",
        "",
        f"- Evaluation mode: {summary_payload['evaluation_mode']}",
        f"- Benchmark: {cfg.analysis.pairwise_benchmark}",
        f"- Best composite strategy: {best_strategy}",
        f"- Strategies evaluated: {', '.join(strategy_table['strategy'].tolist())}",
        "",
        "## Notes",
        f"- {summary_payload['train_window_usage']}",
        "- Bootstrap confidence intervals are computed over split-level aggregated metrics.",
        "- Transaction-cost sensitivity is recomputed from stored gross returns and turnover, without rerunning the experiment.",
    ]
    if benchmark_row is not None:
        lines.extend(
            [
                "",
                "## Benchmark snapshot",
                f"- CAGR mean: {benchmark_row['cagr_mean']:.4f}",
                f"- Sharpe mean: {benchmark_row['sharpe_mean']:.4f}",
                f"- Max drawdown mean: {benchmark_row['max_drawdown_mean']:.4f}",
            ]
        )
    (report_dir / "report_summary.md").write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "run_dir": str(run_dir),
        "core_files": sorted([p.name for p in run_dir.glob("summary*.csv")]),
        "report_files": sorted([p.name for p in report_dir.iterdir() if p.is_file()]),
        "plot_files": sorted([p.name for p in plots_dir.iterdir() if p.is_file()]),
    }
    _write_json(run_dir / "manifest.json", manifest)

    return {
        "run_dir": str(run_dir),
        "plots_dir": str(plots_dir),
        "report_dir": str(report_dir),
        "manifest": str(run_dir / "manifest.json"),
    }
