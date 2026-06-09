from __future__ import annotations

import argparse
import os
from pathlib import Path

from mas_stock_agents.ml.runner import run_ml_agents_pipeline
from mas_stock_agents.utils.runtime import configure_runtime

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "quick_smoke.yaml"


def main() -> None:
    configure_runtime()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("MAS_STOCK_ML_AGENTS_CONFIG", DEFAULT_CONFIG))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if args.output:
        from mas_stock_agents.ml.experiment import run_experiment

        result = run_experiment(config_path, output_dir=args.output)
    else:
        result = run_ml_agents_pipeline(config_path)
    print("Experiment finished")
    print(f"  run:         {result.run_dir}")
    print(f"  metrics:     {result.metrics_path}")
    print(f"  curves:      {result.curves_path}")
    print(f"  train rows:  {result.n_train_rows}")
    print(f"  valid rows:  {result.n_valid_rows}")
    print(f"  test rows:   {result.n_test_rows}")
    print(f"  methods:     {result.n_methods}")


if __name__ == "__main__":
    main()
