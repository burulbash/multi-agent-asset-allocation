from __future__ import annotations

import argparse
from pathlib import Path

from mas_stock_agents.data.pipeline import build_dataset_from_yaml, setup_dataset_logging
from mas_stock_agents.data.synthetic import make_synthetic_market_panel
from mas_stock_agents.utils.runtime import configure_runtime

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dataset_full.yaml")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--sample-output", default="data/sample_market_panel.csv")
    parser.add_argument("--sample-days", type=int, default=760)
    parser.add_argument("--sample-seed", type=int, default=42)
    args = parser.parse_args()
    configure_runtime()
    if args.sample:
        out = PROJECT_ROOT / args.sample_output
        make_synthetic_market_panel(out, n_days=args.sample_days, seed=args.sample_seed)
        print("Sample dataset built")
        print(f"  csv: {out}")
        return
    setup_dataset_logging()
    result = build_dataset_from_yaml(PROJECT_ROOT / args.config)
    print("Full dataset built")
    print(f"  csv:     {PROJECT_ROOT / result.out_csv}")
    print(f"  meta:    {PROJECT_ROOT / result.meta_path}")
    print(f"  rows:    {result.rows}")
    print(f"  steps:   {result.n_steps}")
    print(f"  symbols: {result.n_symbols}")
    print(f"  range:   {result.date_min} .. {result.date_max}")


if __name__ == "__main__":
    main()
