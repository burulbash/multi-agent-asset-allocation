from __future__ import annotations

import argparse
from pathlib import Path

from mas_stock_agents.data.synthetic import make_synthetic_market_panel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/sample_market_panel.csv")
    parser.add_argument("--days", type=int, default=760)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    make_synthetic_market_panel(Path(args.output), n_days=args.days, seed=args.seed)


if __name__ == "__main__":
    main()
