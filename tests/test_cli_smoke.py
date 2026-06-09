from __future__ import annotations

import os
import subprocess
import sys

import yaml

from mas_stock_agents.data.synthetic import make_synthetic_market_panel


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "LOKY_MAX_CPU_COUNT": "1",
        }
    )
    return env


def test_cli_tiny_config_end_to_end(tmp_path) -> None:
    data_path = tmp_path / "sample_market_panel.csv"
    out_dir = tmp_path / "runs"
    make_synthetic_market_panel(data_path, n_days=160, seed=5, symbols=("SPY", "QQQ", "TLT", "GLD"))
    cfg = {
        "data_path": str(data_path),
        "output_dir": str(out_dir),
        "run_name": "cli_smoke",
        "split": {
            "train_start": "2017-01-02",
            "train_end": "2017-04-14",
            "valid_start": "2017-04-17",
            "valid_end": "2017-05-26",
            "test_start": "2017-05-29",
            "test_end": "2017-07-31",
            "horizons": [1, 5, 21],
            "purge_embargo": True,
            "embargo_days": 1,
        },
        "features": {"windows": [5, 20], "include_symbol_dummies": False},
        "portfolio": {"top_k": 2, "max_weight": 0.6, "transaction_cost_bps": 0.0},
        "ranking": {"enabled": False},
        "controllers": {"random_search_trials": 2, "max_blend_agents": 2},
        "statistics": {"bootstrap_samples": 5},
        "enabled_methods": ["equal_weight", "momentum", "supervised_ridge", "random_simplex_policy_validated"],
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-m", "mas_stock_agents.cli", "run", "--config", str(cfg_path)],
        check=True,
        capture_output=True,
        env=_subprocess_env(),
        text=True,
        timeout=60,
    )
    assert "cli_smoke" in completed.stdout
    assert (out_dir / "cli_smoke" / "tables" / "main_leaderboard_clean.csv").exists()


def test_real_quick_smoke_config_in_process(tmp_path) -> None:
    from mas_stock_agents.ml.experiment import run_experiment

    summary = run_experiment("configs/quick_smoke.yaml", output_dir=tmp_path / "runs")
    assert summary.n_methods == 5
    assert (tmp_path / "runs" / "quick_smoke" / "tables" / "main_leaderboard_clean.csv").exists()
