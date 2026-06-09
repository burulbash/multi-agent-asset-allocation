from __future__ import annotations

import subprocess
import sys


def test_ml_package_import_does_not_eagerly_load_heavy_training_stack() -> None:
    code = "import sys, mas_stock_agents.ml, mas_stock_agents.cli; print('torch' in sys.modules, 'sklearn' in sys.modules)"
    completed = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, timeout=15)
    assert completed.stdout.strip() == "False False"


def test_runner_import_does_not_eagerly_load_heavy_training_stack() -> None:
    code = (
        "import sys; "
        "from mas_stock_agents.ml.runner import run_ml_agents_pipeline; "
        "print('torch' in sys.modules, 'sklearn' in sys.modules, callable(run_ml_agents_pipeline))"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, timeout=15)
    assert completed.stdout.strip() == "False False True"


def test_quick_smoke_run_does_not_import_torch(tmp_path) -> None:
    code = (
        "import sys; "
        "from mas_stock_agents.ml.experiment import run_experiment; "
        f"run_experiment('configs/quick_smoke.yaml', output_dir=r'{tmp_path / 'runs'}'); "
        "print('torch' in sys.modules)"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, timeout=45)
    assert completed.stdout.strip() == "False"
