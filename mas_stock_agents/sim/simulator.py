from __future__ import annotations

import os
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from tqdm import tqdm

from mas_stock_agents.config import RootConfig
from mas_stock_agents.utils import ensure_dir, save_json
from mas_stock_agents.data.dataset import load_market_data
from mas_stock_agents.market.market import Market, MarketParams
from mas_stock_agents.market.types import Order, Trade

from mas_stock_agents.agents.noise import NoiseTrader, NoiseConfig
from mas_stock_agents.agents.trend import TrendFollower, TrendConfig
from mas_stock_agents.agents.mean_reversion import MeanReversionTrader, MeanRevConfig
from mas_stock_agents.agents.market_maker import MarketMaker, MarketMakerConfig
from mas_stock_agents.agents.ensemble import EnsembleAgent, EnsembleConfig
from mas_stock_agents.agents.risk_manager import RiskManager, RiskManagerConfig

from mas_stock_agents.sim.metrics import compute
from mas_stock_agents.sim.plots import plot_nav, plot_drawdown


class Portfolio:
    def __init__(
        self,
        symbols: List[str],
        initial_cash: float,
        max_position_abs: int,
        allow_short: bool,
        tick_size: float,
    ):
        self.cash = float(initial_cash)
        self.positions: Dict[str, int] = {s: 0 for s in symbols}
        self.max_pos = int(max_position_abs)
        self.allow_short = bool(allow_short)
        self.tick_size = float(tick_size)

    def mark_to_market(self, obs: Dict[str, Dict[str, float]]) -> float:
        nav = self.cash
        for s, q in self.positions.items():
            nav += q * float(obs[s]["mid"])
        return float(nav)

    def clamp_qty(self, symbol: str, side: str, qty: int) -> int:
        qty = int(max(0, qty))
        if qty == 0:
            return 0

        cur = int(self.positions.get(symbol, 0))
        sign = 1 if side == "buy" else -1
        new = cur + sign * qty

        if (not self.allow_short) and new < 0:
            qty = max(0, cur)
            new = cur - qty

        if abs(new) > self.max_pos:
            allowed = self.max_pos - abs(cur)
            qty = max(0, min(qty, allowed))

        return int(qty)

    def apply_trade(self, tr: Trade) -> None:
        sign = 1 if tr.side == "buy" else -1
        self.cash -= sign * tr.price * tr.qty
        self.cash -= float(tr.commission)
        self.positions[tr.symbol] = int(self.positions.get(tr.symbol, 0) + sign * tr.qty)


def _coupon_cashflow(df_t: pd.DataFrame, positions: Dict[str, int]) -> float:
    # coupon per unit per step (positive for long, negative for short)
    if "coupon" not in df_t.columns:
        return 0.0
    cf = 0.0
    for sym, q in positions.items():
        if sym not in df_t.index:
            continue
        row = df_t.loc[sym]
        if "coupon" in row.index and pd.notna(row["coupon"]):
            cf += float(row["coupon"]) * float(q)
    return float(cf)


def run_simulation(cfg: RootConfig) -> None:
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

    portfolio = Portfolio(
        symbols=symbols,
        initial_cash=cfg.market.initial_cash,
        max_position_abs=cfg.portfolio.max_position_abs,
        allow_short=cfg.portfolio.allow_short,
        tick_size=cfg.market.tick_size,
    )

    agents = []
    a = cfg.agents

    if a.get("noise", {}).get("enabled", False):
        c = a["noise"]
        for i in range(int(c["n_agents"])):
            agents.append(
                NoiseTrader(
                    f"noise_{i}",
                    NoiseConfig(float(c["trade_prob"]), int(c["max_qty"])),
                    seed=cfg.seed + 10000 + i,
                )
            )

    if a.get("trend", {}).get("enabled", False):
        c = a["trend"]
        for i in range(int(c["n_agents"])):
            agents.append(TrendFollower(f"trend_{i}", TrendConfig(int(c["lookback"]), int(c["max_qty"]))))

    if a.get("mean_reversion", {}).get("enabled", False):
        c = a["mean_reversion"]
        for i in range(int(c["n_agents"])):
            agents.append(
                MeanReversionTrader(
                    f"mr_{i}", MeanRevConfig(int(c["lookback"]), float(c["z_entry"]), int(c["max_qty"]))
                )
            )

    mm = None
    if a.get("market_maker", {}).get("enabled", False):
        c = a["market_maker"]
        mm = MarketMaker(
            "mm_0",
            MarketMakerConfig(
                max_inventory_abs=int(c["max_inventory_abs"]),
                quote_depth_levels=int(c["quote_depth_levels"]),
                quote_level_qty=int(c["quote_level_qty"]),
                inventory_skew_bps=float(c["inventory_skew_bps"]),
            ),
        )

    ensemble = None
    if a.get("ensemble", {}).get("enabled", False):
        c = a["ensemble"]
        ensemble = EnsembleAgent(
            "ensemble",
            EnsembleConfig(int(c["warmup_steps"]), int(c["max_qty"]), float(c["learning_rate"]), float(c["weight_floor"])),
            seed=cfg.seed + 77,
        )

    risk = None
    if a.get("risk_manager", {}).get("enabled", False):
        c = a["risk_manager"]
        risk = RiskManager(
            "risk_manager",
            RiskManagerConfig(
                max_drawdown=float(c["max_drawdown"]),
                var_level=float(c["var_level"]),
                cvar_level=float(c["cvar_level"]),
                var_window=int(c["var_window"]),
                hard_stop_on_dd=bool(c["hard_stop_on_dd"]),
                risk_scale_min=float(c["risk_scale_min"]),
                risk_scale_max=float(c["risk_scale_max"]),
            ),
        )

    ensure_dir(cfg.simulation.outputs_dir)

    history: Dict[str, Any] = {
        "prices": {s: [] for s in symbols},
        "nav_series": [],
        "portfolio_returns": [],
        "orders_pool": [],
        "ensemble_orders": [],
    }

    trades_log: List[Dict[str, Any]] = []
    prev_nav = None

    pbar = tqdm(total=n_steps, desc="Simulating", ncols=92)

    while market.has_next():
        t = market.current_time()
        obs = market.get_obs()
        df_t = market._by_time[t]  # indexed by symbol

        for s in symbols:
            history["prices"][s].append(float(obs[s]["mid"]))

        # bond coupon accrual
        portfolio.cash += _coupon_cashflow(df_t, portfolio.positions)

        nav = portfolio.mark_to_market(obs)
        history["nav_series"].append(nav)
        if prev_nav is not None:
            history["portfolio_returns"].append(float(nav / prev_nav - 1.0))
        prev_nav = nav

        # rebuild books around mid
        market.build_books(obs)

        # orders pool: market maker (limit) + other agents (market)
        orders: List[Order] = []
        if mm is not None:
            orders.extend(mm.on_step(t, obs, {"positions": portfolio.positions, "tick_size": portfolio.tick_size}, history))
        for ag in agents:
            orders.extend(ag.on_step(t, obs, {"positions": portfolio.positions, "tick_size": portfolio.tick_size}, history))

        history["orders_pool"] = orders

        # ensemble converts pool → final market orders
        ens_orders: List[Order] = []
        if ensemble is not None:
            ens_orders = ensemble.on_step(t, obs, {"positions": portfolio.positions, "tick_size": portfolio.tick_size}, history)
        history["ensemble_orders"] = ens_orders

        final_orders = ens_orders
        if risk is not None:
            final_orders = risk.on_step(t, obs, {"positions": portfolio.positions, "tick_size": portfolio.tick_size}, history)

        # clamp position limits
        clamped: List[Order] = []
        for o in final_orders:
            q = portfolio.clamp_qty(o.symbol, o.side, o.qty)
            if q > 0:
                clamped.append(Order(**{**o.__dict__, "qty": int(q)}))

        trades = market.process_orders(clamped)
        for tr in trades:
            portfolio.apply_trade(tr)
            trades_log.append(
                {
                    "time": tr.time,
                    "symbol": tr.symbol,
                    "side": tr.side,
                    "qty": tr.qty,
                    "price": tr.price,
                    "commission": tr.commission,
                    "impact": tr.impact,
                    "reason": tr.reason,
                    "cash": portfolio.cash,
                    **{f"pos_{s}": portfolio.positions[s] for s in symbols},
                }
            )

        # online update of ensemble weights (heuristic attribution)
        if ensemble is not None and len(history["portfolio_returns"]) > 0 and t > ensemble.cfg.warmup_steps:
            last_r = float(history["portfolio_returns"][-1])
            reason_scores: Dict[str, float] = {}
            for o in orders:
                if o.order_type == "market" and o.reason not in ("ensemble", "risk_filtered"):
                    reason_scores[o.reason] = reason_scores.get(o.reason, 0.0) + float(o.score)
            ssum = sum(reason_scores.values()) + 1e-12
            perf = {r: last_r * (v / ssum) for r, v in reason_scores.items()} if ssum > 0 else {}
            ensemble.update(perf)

        if (t % int(cfg.simulation.log_every)) == 0 and t > 0:
            pbar.set_postfix({"NAV": f"{nav:,.0f}", "Cash": f"{portfolio.cash:,.0f}"})

        market.step()
        pbar.update(1)

    pbar.close()

    nav_arr = np.array(history["nav_series"], dtype=float)
    perf = compute(nav_arr)

    out_dir = cfg.simulation.outputs_dir
    pd.DataFrame(trades_log).to_csv(os.path.join(out_dir, "trades.csv"), index=False)

    save_json(
        os.path.join(out_dir, "metrics.json"),
        {
            "total_return": perf.total_return,
            "sharpe": perf.sharpe,
            "max_drawdown": perf.max_drawdown,
            "var_95": perf.var_95,
            "cvar_95": perf.cvar_95,
            "final_cash": portfolio.cash,
            "final_positions": portfolio.positions,
            "ensemble_weights": (ensemble.weights if ensemble is not None else {}),
            "notes": {
                "lob": "Per-step rebuilt LOB with price levels, FIFO queues, and size-dependent impact.",
                "bond": "Bond modeled via yield->price (duration/convexity) in dataset; coupon accrual from column 'coupon'.",
            },
        },
    )

    if cfg.simulation.plot:
        plot_nav(nav_arr, os.path.join(out_dir, "nav.png"))
        plot_drawdown(nav_arr, os.path.join(out_dir, "drawdown.png"))

    print("\nDone. Outputs in:", out_dir)
