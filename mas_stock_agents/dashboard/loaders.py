from __future__ import annotations

from pathlib import Path

import pandas as pd


def list_runs(root: str | Path = "outputs/runs") -> list[Path]:
    base = Path(root)
    if not base.exists():
        return []
    return sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)


def find_latest_run(root: str | Path = "outputs/runs") -> Path | None:
    runs = list_runs(root)
    return runs[0] if runs else None


def load_table(run_dir: Path, name: str) -> pd.DataFrame:
    path = run_dir / "tables" / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_curve(run_dir: Path, name: str) -> pd.DataFrame:
    path = run_dir / "curves" / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()
