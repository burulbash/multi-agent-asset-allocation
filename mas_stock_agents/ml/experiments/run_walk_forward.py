from __future__ import annotations

from mas_stock_agents.ml.experiment import run_experiment


def main() -> None:
    run_experiment("configs/full_experiment.yaml")


if __name__ == "__main__":
    main()
