from __future__ import annotations

import argparse

from mas_stock_agents.cli import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/quick_smoke.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    argv = ["run", "--config", args.config]
    if args.data is not None:
        argv.extend(["--data", args.data])
    if args.output is not None:
        argv.extend(["--output", args.output])
    raise SystemExit(main(argv))
