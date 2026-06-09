from __future__ import annotations

from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement


def _requirement_lines(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and not line.startswith("-r "):
            lines.append(line)
    return lines


def test_requirements_files_are_parseable() -> None:
    paths = [Path("requirements.txt"), Path("requirements-dev.txt")]
    bad: list[str] = []
    for path in paths:
        for line in _requirement_lines(path):
            try:
                Requirement(line)
            except InvalidRequirement:
                bad.append(f"{path}: {line}")
    assert bad == []


def test_py_typed_marker_exists() -> None:
    assert Path("mas_stock_agents/py.typed").exists()


def test_sample_full_methods_config_replaces_sample_final_name() -> None:
    assert Path("configs/sample_full_methods.yaml").exists()
    assert not Path("configs/final_experiment.yaml").exists()
