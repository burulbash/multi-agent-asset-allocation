from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mas_stock_agents.utils.runtime import configure_runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mas-agents", description="Run portfolio allocation experiments.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run an experiment config.")
    run.add_argument("--config", required=True, help="YAML config path.")
    run.add_argument("--data", default=None, help="Override input dataset path.")
    run.add_argument("--output", default=None, help="Override output root directory.")

    ablation = sub.add_parser("ablation", help="Run an ablation config.")
    ablation.add_argument("--config", default="configs/ablation.yaml")
    ablation.add_argument("--output", default=None)

    sub.add_parser("dashboard", help="Start the Streamlit dashboard.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        from mas_stock_agents.ml.config import load_config
        from mas_stock_agents.ml.experiment import config_needs_torch

        cfg = load_config(Path(args.config))
        configure_runtime(configure_torch=config_needs_torch(cfg))
        from mas_stock_agents.ml.experiment import run_experiment

        summary = run_experiment(Path(args.config), data_path=args.data, output_dir=args.output)
        print(summary.run_dir)
        return 0
    if args.command == "ablation":
        configure_runtime()
        from mas_stock_agents.ml.experiments.run_ablation import run_ablation_suite

        run_dir = run_ablation_suite(Path(args.config), output_dir=args.output)
        print(run_dir)
        return 0
    if args.command == "dashboard":
        from mas_stock_agents.dashboard.cli import run

        run()
        return 0
    return 2


def run() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
