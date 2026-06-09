from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
import torch

from .dqn import DQNAgent
from .env import MultiAgentTradingEnv, SingleAssetTradingEnv, load_env_panel


def eval_rl(config_path: str | Path, checkpoint_dir: str | Path | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding='utf-8')) or {}
    torch.set_num_threads(int(cfg.get('training', {}).get('num_threads', 1)))
    panel = load_env_panel(cfg['data']['csv_path'])
    out_dir = Path(checkpoint_dir or cfg.get('evaluation', {}).get('checkpoint_dir') or cfg.get('outputs', {}).get('out_dir', 'outputs/rl_eval'))
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = str(cfg.get('mode', 'dqn')).lower()
    episodes = int(cfg.get('evaluation', {}).get('episodes', 5))
    rows: List[Dict[str, float]] = []
    if mode == 'dqn':
        symbol = cfg.get('env', {}).get('symbol', panel.symbols[0])
        env = SingleAssetTradingEnv(panel, symbol=symbol, window=int(cfg.get('env', {}).get('window', 30)), cost_bps=float(cfg.get('env', {}).get('cost_bps', 10.0)))
        agent = DQNAgent(state_dim=env.state_dim, action_dim=3, hidden_dim=int(cfg.get('model', {}).get('hidden_dim', 128)), device=str(cfg.get('training', {}).get('device', 'cpu')))
        agent.load(out_dir / 'best_or_last.pt')
        rng = np.random.default_rng(int(cfg.get('seed', 42)))
        for ep in range(1, episodes + 1):
            s = env.reset()
            done = False
            rew = 0.0
            steps = 0
            while not done:
                st = env.step(agent.act(s, rng, greedy=True))
                rew += st.reward
                s = st.next_state
                done = st.done
                steps += 1
            rows.append({'episode': ep, 'reward': rew, 'steps': steps})
    else:
        symbols = cfg.get('env', {}).get('symbols', panel.symbols[:4])
        env = MultiAgentTradingEnv(panel, symbols=symbols, window=int(cfg.get('env', {}).get('window', 30)), cost_bps=float(cfg.get('env', {}).get('cost_bps', 10.0)), shared_reward=bool(cfg.get('env', {}).get('shared_reward', True)))
        agents = {s: DQNAgent(state_dim=env.obs_dim, action_dim=3, hidden_dim=int(cfg.get('model', {}).get('hidden_dim', 128)), device=str(cfg.get('training', {}).get('device', 'cpu'))) for s in symbols}
        for s in symbols:
            ckpt = out_dir / f'{s}_best_or_last.pt'
            if ckpt.exists():
                agents[s].load(ckpt)
        rng = np.random.default_rng(int(cfg.get('seed', 42)))
        for ep in range(1, episodes + 1):
            obs = env.reset()
            done = False
            rew = 0.0
            steps = 0
            while not done:
                obs, rewards, done, _ = env.step({s: agents[s].act(obs[s], rng, greedy=True) for s in symbols})
                rew += float(np.mean(list(rewards.values())))
                steps += 1
            rows.append({'episode': ep, 'reward': rew, 'steps': steps})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'eval_metrics.csv', index=False)
    summary = {
        'mean_reward': float(df['reward'].mean()) if not df.empty else 0.0,
        'std_reward': float(df['reward'].std(ddof=1)) if len(df) > 1 else 0.0,
        'best_reward': float(df['reward'].max()) if not df.empty else 0.0,
        'episodes': episodes,
        'mode': mode,
        'artifact_type': 'eval',
        'artifact_stage': 'rl_eval_run',
        'metric_window': 'greedy_evaluation_episodes',
        'run_semantics': 'checkpoint evaluated greedily',
        'status': 'evaluation',
        'model': 'dqn',
        'task': 'reinforcement_learning',
    }
    (out_dir / 'eval_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    pd.DataFrame([summary]).to_csv(out_dir / 'summary_eval.csv', index=False)
    (out_dir / 'summary_eval.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return out_dir
