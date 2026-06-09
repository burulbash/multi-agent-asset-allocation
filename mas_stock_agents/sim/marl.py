from __future__ import annotations

import os
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from mas_stock_agents.config import RootConfig
from mas_stock_agents.utils import ensure_dir, save_json
from mas_stock_agents.data.dataset import load_market_data
from mas_stock_agents.market.market import Market, MarketParams
from mas_stock_agents.market.types import Order
from mas_stock_agents.sim.simulator import Portfolio, _coupon_cashflow
from mas_stock_agents.sim.metrics import compute

ACTIONS = [-1, 0, 1]  # sell, hold, buy


def _discretize(x: float, bins: List[float]) -> int:
    for i, b in enumerate(bins):
        if x <= b:
            return i
    return len(bins)


def state_features(prices: List[float], vol: float, lookback: int) -> Tuple[int, int]:
    if len(prices) < lookback + 1:
        mom = 0.0
    else:
        mom = prices[-1] / prices[-lookback] - 1.0

    mom_bin = _discretize(mom, bins=[-0.03, -0.01, 0.0, 0.01, 0.03])
    vol_bin = _discretize(vol, bins=[0.005, 0.01, 0.02, 0.03])
    return mom_bin, vol_bin


class QAgent:
    def __init__(self, agent_id: str, symbols: List[str], alpha: float, gamma: float, seed: int):
        self.agent_id = agent_id
        self.symbols = symbols
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)
        self.Q: Dict[Tuple[str, int, int, int], float] = {}  # (sym, mom_bin, vol_bin, a_idx) -> Q

    def q(self, sym: str, s: Tuple[int, int], a_idx: int) -> float:
        return float(self.Q.get((sym, s[0], s[1], a_idx), 0.0))

    def act(self, sym: str, s: Tuple[int, int], eps: float) -> int:
        if self.rng.uniform() < eps:
            return int(self.rng.integers(0, len(ACTIONS)))
        qs = [self.q(sym, s, i) for i in range(len(ACTIONS))]
        return int(np.argmax(qs))

    def update(self, sym: str, s: Tuple[int, int], a_idx: int, r: float, s2: Tuple[int, int]) -> None:
        old = self.q(sym, s, a_idx)
        best_next = max(self.q(sym, s2, i) for i in range(len(ACTIONS)))
        target = float(r + self.gamma * best_next)
        self.Q[(sym, s[0], s[1], a_idx)] = float(old + self.alpha * (target - old))


def train_marl(cfg: RootConfig) -> None:
    if not cfg.marl or not cfg.marl.get("enabled", False):
        raise SystemExit("В конфиге не включён marl.enabled=true")

    df = load_market_data(cfg.data.path)
    n_steps = int(min(cfg.data.n_steps, df["time"].max() + 1))
    df = df[df["time"] < n_steps].copy()

    market = Market(
        df,
        MarketParams(
            tick_size=cfg.market.tick_size,
            base_spread_bps=cfg.market.base_spread_bps,
            depth_levels=cfg.market.depth_levels,
            level_qty=cfg.market.level_qty,
            commission_bps=cfg.market.commission_bps,
            impact_bps=cfg.market.impact_bps,
        ),
    )
    symbols = market.symbols

    mcfg = cfg.marl
    n_agents = int(mcfg["n_agents"])
    episodes = int(mcfg["episodes"])
    alpha = float(mcfg["alpha"])
    gamma = float(mcfg["gamma"])
    eps = float(mcfg["epsilon_start"])
    eps_end = float(mcfg["epsilon_end"])
    eps_decay = float(mcfg["epsilon_decay"])
    lookback = int(mcfg["lookback"])

    agents = [QAgent(f"q_{i}", symbols, alpha, gamma, seed=cfg.seed + 9000 + i) for i in range(n_agents)]

    out_dir = cfg.simulation.outputs_dir
    ensure_dir(out_dir)

    for ep in range(1, episodes + 1):
        market._idx = 0
        portfolio = Portfolio(symbols, cfg.market.initial_cash, cfg.portfolio.max_position_abs, cfg.portfolio.allow_short, cfg.market.tick_size)

        history = {"prices": {s: [] for s in symbols}, "nav_series": [], "portfolio_returns": []}
        prev_nav = None

        pbar = tqdm(total=n_steps, desc=f"MARL ep {ep}/{episodes} eps={eps:.2f}", ncols=92, leave=False)

        while market.has_next():
            t = market.current_time()
            obs = market.get_obs()
            df_t = market._by_time[t]

            for s in symbols:
                history["prices"][s].append(float(obs[s]["mid"]))

            portfolio.cash += _coupon_cashflow(df_t, portfolio.positions)

            nav_before = portfolio.mark_to_market(obs)
            history["nav_series"].append(nav_before)
            if prev_nav is not None:
                history["portfolio_returns"].append(float(nav_before / prev_nav - 1.0))
            prev_nav = nav_before

            market.build_books(obs)

            orders: List[Order] = []
            cache: List[Tuple[QAgent, str, Tuple[int, int], int]] = []

            for ag in agents:
                for sym in symbols:
                    s = state_features(history["prices"][sym], float(obs[sym]["vol_est"]), lookback=lookback)
                    a_idx = ag.act(sym, s, eps=eps)
                    action = ACTIONS[a_idx]
                    if action == 0:
                        continue

                    side = "buy" if action > 0 else "sell"
                    qty = 2
                    q = portfolio.clamp_qty(sym, side, qty)
                    if q > 0:
                        orders.append(Order(ag.agent_id, sym, side, int(q), "market", reason="marl", score=0.5))
                        cache.append((ag, sym, s, a_idx))

            trades = market.process_orders(orders)
            for tr in trades:
                portfolio.apply_trade(tr)

            nav_after = portfolio.mark_to_market(obs)
            r = float(nav_after - nav_before) / max(1.0, nav_before)  # cooperative reward

            for ag, sym, s, a_idx in cache:
                s2 = state_features(history["prices"][sym], float(obs[sym]["vol_est"]), lookback=lookback)
                ag.update(sym, s, a_idx, r, s2)

            market.step()
            pbar.update(1)

        pbar.close()
        eps = max(eps_end, eps * eps_decay)

        nav_arr = np.array(history["nav_series"], dtype=float)
        perf = compute(nav_arr)
        save_json(
            os.path.join(out_dir, f"marl_metrics_ep{ep}.json"),
            {
                "episode": ep,
                "total_return": perf.total_return,
                "sharpe": perf.sharpe,
                "max_drawdown": perf.max_drawdown,
                "var_95": perf.var_95,
                "cvar_95": perf.cvar_95,
                "epsilon": eps,
            },
        )

    for ag in agents:
        rows = []
        for (sym, sm, sv, a), val in ag.Q.items():
            rows.append({"symbol": sym, "s_mom": sm, "s_vol": sv, "a_idx": a, "action": ACTIONS[a], "Q": val})
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"Q_{ag.agent_id}.csv"), index=False)

    print("MARL training finished. Outputs in:", out_dir)
