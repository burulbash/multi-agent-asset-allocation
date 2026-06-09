from __future__ import annotations

from pathlib import Path

from mas_stock_agents.dashboard.loaders import find_latest_run


def main() -> None:
    run = find_latest_run("outputs/runs")
    if run is None:
        raise SystemExit("No run found")
    print(Path(run).resolve())


if __name__ == "__main__":
    main()
