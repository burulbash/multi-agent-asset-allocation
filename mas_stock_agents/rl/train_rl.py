from __future__ import annotations

from pathlib import Path

import yaml

from .marl_idqn import train_dqn, train_marl_idqn


def train_rl(config_path: str | Path) -> Path:
    cfg=yaml.safe_load(Path(config_path).read_text(encoding='utf-8')) or {}; mode=str(cfg.get('mode','dqn')).lower()
    if mode == 'dqn': return train_dqn(config_path)
    if mode in {'marl_idqn','idqn','independent_dqn'}: return train_marl_idqn(config_path)
    raise KeyError(f'Unknown RL mode: {mode}')
