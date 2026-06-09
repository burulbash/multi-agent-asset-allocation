from __future__ import annotations

import pytest
import yaml

from mas_stock_agents.ml.config import load_config
from mas_stock_agents.ml.experiment import run_experiment


def test_unknown_section_key_raises(tmp_path) -> None:
    cfg = {
        "data_path": "data/sample_market_panel.csv",
        "portfolio": {"max_weight_typo": 0.4},
        "enabled_methods": ["equal_weight"],
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(path)


def test_unknown_enabled_method_raises_before_data_load(tmp_path) -> None:
    cfg = {
        "data_path": str(tmp_path / "missing.csv"),
        "output_dir": str(tmp_path / "runs"),
        "enabled_methods": ["equal_weight", "not_a_method"],
    }
    path = tmp_path / "bad_method.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown enabled_methods"):
        run_experiment(path)


def test_output_overwrite_policy_is_explicit(tmp_path) -> None:
    existing = tmp_path / "runs" / "existing"
    existing.mkdir(parents=True)
    cfg = {
        "data_path": "data/sample_market_panel.csv",
        "output_dir": str(tmp_path / "runs"),
        "run_name": "existing",
        "enabled_methods": ["equal_weight"],
    }
    path = tmp_path / "existing.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(FileExistsError, match="Run directory already exists"):
        run_experiment(path)


def test_unknown_output_section_key_raises(tmp_path) -> None:
    cfg = {"output": {"dir": str(tmp_path), "overwrite_typo": True}, "enabled_methods": ["equal_weight"]}
    path = tmp_path / "bad_output.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys in section 'output'"):
        load_config(path)
