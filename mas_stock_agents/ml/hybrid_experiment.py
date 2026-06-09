from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from mas_stock_agents.portfolio.panel import load_panel_from_csv
from mas_stock_agents.portfolio.walkforward import generate_walkforward_splits

from .train_supervised import train_supervised


def _carve_validation_dates(train_start: pd.Timestamp, train_end: pd.Timestamp, validation_fraction: float, min_validation_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    if train_end <= train_start:
        return train_start, train_end
    full_days = max(1, (train_end - train_start).days)
    valid_days = max(min_validation_days, int(full_days * validation_fraction))
    valid_days = min(valid_days, max(20, full_days // 2))
    valid_start = train_end - pd.Timedelta(days=valid_days)
    if valid_start <= train_start:
        valid_start = train_start + pd.Timedelta(days=min_validation_days)
    inner_train_end = valid_start - pd.Timedelta(days=1)
    if inner_train_end <= train_start:
        inner_train_end = train_start + pd.Timedelta(days=max(10, min_validation_days // 2))
        valid_start = inner_train_end + pd.Timedelta(days=1)
    return inner_train_end, valid_start


def run_hybrid_experiment(config_path: str | Path) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding='utf-8')) or {}
    panel = load_panel_from_csv(cfg['data']['csv_path'])
    out_dir = Path(cfg.get('outputs', {}).get('out_dir', 'outputs/ml_hybrid_runs'))
    out_dir.mkdir(parents=True, exist_ok=True)
    w = cfg.get('walkforward', {'train_years': 5, 'test_years': 1, 'step_years': 1})
    validation_fraction = float(cfg.get('walkforward', {}).get('validation_fraction', 0.15))
    min_validation_days = int(cfg.get('walkforward', {}).get('min_validation_days', 45))
    splits = generate_walkforward_splits(
        panel.dates,
        train_years=int(w.get('train_years', 5)),
        test_years=int(w.get('test_years', 1)),
        step_years=int(w.get('step_years', 1)),
        start_date=w.get('start_date'),
        end_date=w.get('end_date'),
    )
    rows: List[Dict[str, Any]] = []
    for i, s in enumerate(splits):
        split_dir = out_dir / f"split_{i:02d}_{s.test_start.date()}_{s.test_end.date()}"
        split_dir.mkdir(parents=True, exist_ok=True)
        inner_train_end, valid_start = _carve_validation_dates(pd.Timestamp(s.train_start), pd.Timestamp(s.train_end), validation_fraction, min_validation_days)
        scfg = copy.deepcopy(cfg)
        scfg.setdefault('splits', {})
        scfg['splits'].update(
            {
                'train_start': str(pd.Timestamp(s.train_start).date()),
                'train_end': str(inner_train_end.date()),
                'valid_start': str(valid_start.date()),
                'valid_end': str(pd.Timestamp(s.train_end).date()),
                'test_start': str(pd.Timestamp(s.test_start).date()),
                'test_end': str(pd.Timestamp(s.test_end).date()),
                'eval_start': str(pd.Timestamp(s.test_start).date()),
                'eval_end': str(pd.Timestamp(s.test_end).date()),
            }
        )
        scfg.setdefault('outputs', {})['out_dir'] = str(split_dir)
        tmp = split_dir / '_tmp_config.yaml'
        tmp.write_text(yaml.safe_dump(scfg, sort_keys=False), encoding='utf-8')
        run_path = train_supervised(tmp)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        mp = run_path / 'metrics.json'
        if mp.exists():
            rows.append(
                {
                    'split': i,
                    'train_start': str(pd.Timestamp(s.train_start).date()),
                    'train_end': str(inner_train_end.date()),
                    'valid_start': str(valid_start.date()),
                    'valid_end': str(pd.Timestamp(s.train_end).date()),
                    'test_start': str(pd.Timestamp(s.test_start).date()),
                    'test_end': str(pd.Timestamp(s.test_end).date()),
                'artifact_stage': 'hybrid_walkforward_run',
                'status': 'auxiliary_experiment',
                    **json.loads(mp.read_text(encoding='utf-8')),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'hybrid_summary.csv', index=False)
    if not df.empty:
        non_metric = {'split', 'train_start', 'train_end', 'valid_start', 'valid_end', 'test_start', 'test_end', 'run_mode', 'task', 'checkpoint'}
        num_cols = [c for c in df.columns if c not in non_metric and pd.api.types.is_numeric_dtype(df[c])]
        if num_cols:
            agg = df[num_cols].agg(['mean', 'std', 'median']).T.reset_index().rename(columns={'index': 'metric'})
            agg.to_csv(out_dir / 'hybrid_summary_aggregate.csv', index=False)
    return out_dir
