from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
import torch

from mas_stock_agents.utils import ensure_dir

from .dqn import DQNAgent
from .env import MultiAgentTradingEnv, SingleAssetTradingEnv, load_env_panel
from .replay import ReplayBuffer


def _save_train_artifacts(out_dir: Path, cfg: Dict, metrics: List[Dict[str, float]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config_snapshot.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    df = pd.DataFrame(metrics)
    df.to_csv(out_dir / 'episode_metrics.csv', index=False)
    summary = {
        'episodes': int(len(df)),
        'mean_reward': float(df['reward'].mean()) if not df.empty else 0.0,
        'std_reward': float(df['reward'].std(ddof=1)) if len(df) > 1 else 0.0,
        'best_reward': float(df['reward'].max()) if not df.empty else 0.0,
        'artifact_type': 'train',
        'artifact_stage': 'rl_train_run',
        'metric_window': 'in_training_episode_rewards',
        'run_semantics': 'training episodes only; use eval_summary for held-out greedy evaluation',
        'status': 'training',
        'mode': str(cfg.get('mode', 'dqn')),
        'model': 'dqn',
        'task': 'reinforcement_learning',
    }
    (out_dir / 'train_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    pd.DataFrame([summary]).to_csv(out_dir / 'summary_row.csv', index=False)
    (out_dir / 'summary_row.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')


def train_dqn(config_path: str | Path) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    torch.set_num_threads(int(cfg.get('training', {}).get('num_threads', 1)))
    seed = int(cfg.get('seed', 42))
    rng = np.random.default_rng(seed)
    panel = load_env_panel(cfg['data']['csv_path'])
    symbol = cfg.get('env', {}).get('symbol', panel.symbols[0])
    env = SingleAssetTradingEnv(panel, symbol=symbol, window=int(cfg.get('env', {}).get('window', 30)), cost_bps=float(cfg.get('env', {}).get('cost_bps', 10.0)))
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=3,
        hidden_dim=int(cfg.get('model', {}).get('hidden_dim', 128)),
        gamma=float(cfg.get('training', {}).get('gamma', 0.99)),
        lr=float(cfg.get('training', {}).get('lr', 1e-3)),
        tau=float(cfg.get('training', {}).get('tau', 0.01)),
        epsilon_start=float(cfg.get('training', {}).get('epsilon_start', 1.0)),
        epsilon_end=float(cfg.get('training', {}).get('epsilon_end', 0.05)),
        epsilon_decay=float(cfg.get('training', {}).get('epsilon_decay', 0.995)),
        device=str(cfg.get('training', {}).get('device', 'cpu')),
    )
    replay = ReplayBuffer(capacity=int(cfg.get('training', {}).get('buffer_size', 20000)), state_dim=env.state_dim)
    out_dir = Path(cfg.get('outputs', {}).get('out_dir', 'outputs/rl_runs')) / f'dqn_{symbol}'
    ensure_dir(str(out_dir))
    metrics: List[Dict[str, float]] = []
    episodes = int(cfg.get('training', {}).get('episodes', 50))
    batch_size = int(cfg.get('training', {}).get('batch_size', 64))
    warmup = int(cfg.get('training', {}).get('warmup_steps', 500))
    for ep in range(1, episodes + 1):
        state = env.reset()
        done = False
        ep_reward = 0.0
        losses: List[float] = []
        steps = 0
        while not done:
            action = agent.act(state, rng, greedy=False)
            step = env.step(action)
            replay.push(state, action, step.reward, step.next_state, step.done)
            state = step.next_state
            ep_reward += step.reward
            done = step.done
            steps += 1
            if len(replay) >= max(batch_size, warmup):
                losses.append(agent.update(replay.sample(batch_size, rng))['loss'])
        agent.step_epsilon()
        metrics.append({'episode': ep, 'reward': ep_reward, 'epsilon': agent.epsilon, 'loss': float(np.mean(losses)) if losses else 0.0, 'steps': steps})
        if ep % int(cfg.get('outputs', {}).get('checkpoint_every', 10)) == 0:
            agent.save(out_dir / f'checkpoint_ep{ep}.pt')
    agent.save(out_dir / 'best_or_last.pt')
    _save_train_artifacts(out_dir, cfg, metrics)
    return out_dir


def train_marl_idqn(config_path: str | Path) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    seed = int(cfg.get('seed', 42))
    rng = np.random.default_rng(seed)
    panel = load_env_panel(cfg['data']['csv_path'])
    symbols = cfg.get('env', {}).get('symbols', panel.symbols[:4])
    env = MultiAgentTradingEnv(panel, symbols=symbols, window=int(cfg.get('env', {}).get('window', 30)), cost_bps=float(cfg.get('env', {}).get('cost_bps', 10.0)), shared_reward=bool(cfg.get('env', {}).get('shared_reward', True)))
    tc = cfg.get('training', {})
    shared = bool(tc.get('parameter_sharing', False))
    hd = int(cfg.get('model', {}).get('hidden_dim', 128))
    if shared:
        shared_agent = DQNAgent(
            state_dim=env.obs_dim,
            action_dim=3,
            hidden_dim=hd,
            gamma=float(tc.get('gamma', 0.99)),
            lr=float(tc.get('lr', 1e-3)),
            tau=float(tc.get('tau', 0.01)),
            epsilon_start=float(tc.get('epsilon_start', 1.0)),
            epsilon_end=float(tc.get('epsilon_end', 0.05)),
            epsilon_decay=float(tc.get('epsilon_decay', 0.995)),
            device=str(tc.get('device', 'cpu')),
        )
        agents = {s: shared_agent for s in symbols}
    else:
        agents = {
            s: DQNAgent(
                state_dim=env.obs_dim,
                action_dim=3,
                hidden_dim=hd,
                gamma=float(tc.get('gamma', 0.99)),
                lr=float(tc.get('lr', 1e-3)),
                tau=float(tc.get('tau', 0.01)),
                epsilon_start=float(tc.get('epsilon_start', 1.0)),
                epsilon_end=float(tc.get('epsilon_end', 0.05)),
                epsilon_decay=float(tc.get('epsilon_decay', 0.995)),
                device=str(tc.get('device', 'cpu')),
            )
            for s in symbols
        }
    replays = {s: ReplayBuffer(capacity=int(tc.get('buffer_size', 30000)), state_dim=env.obs_dim) for s in symbols}
    out_dir = Path(cfg.get('outputs', {}).get('out_dir', 'outputs/rl_runs')) / 'marl_idqn'
    ensure_dir(str(out_dir))
    metrics: List[Dict[str, float]] = []
    episodes = int(tc.get('episodes', 50))
    batch_size = int(tc.get('batch_size', 64))
    warmup = int(tc.get('warmup_steps', 500))
    for ep in range(1, episodes + 1):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        losses = {s: [] for s in symbols}
        steps = 0
        while not done:
            actions = {s: agents[s].act(obs[s], rng, greedy=False) for s in symbols}
            nxt, rewards, done, _ = env.step(actions)
            for s in symbols:
                replays[s].push(obs[s], actions[s], rewards[s], nxt[s], done)
                if len(replays[s]) >= max(batch_size, warmup):
                    losses[s].append(agents[s].update(replays[s].sample(batch_size, rng))['loss'])
            obs = nxt
            ep_reward += float(np.mean(list(rewards.values())))
            steps += 1
        for s in (symbols if not shared else [symbols[0]]):
            agents[s].step_epsilon()
        row = {'episode': ep, 'reward': ep_reward, 'steps': steps}
        for s in symbols:
            row[f'loss_{s}'] = float(np.mean(losses[s])) if losses[s] else 0.0
            row[f'epsilon_{s}'] = float(agents[s].epsilon)
        metrics.append(row)
        if ep % int(cfg.get('outputs', {}).get('checkpoint_every', 10)) == 0:
            for s in (symbols if not shared else [symbols[0]]):
                agents[s].save(out_dir / f'{s}_checkpoint_ep{ep}.pt')
    for s in (symbols if not shared else [symbols[0]]):
        agents[s].save(out_dir / f'{s}_best_or_last.pt')
    _save_train_artifacts(out_dir, cfg, metrics)
    return out_dir
