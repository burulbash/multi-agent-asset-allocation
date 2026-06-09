from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .panel import PanelData


def _ensure_long_only(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    w = np.maximum(w, 0.0)
    s = float(w.sum())
    if s <= 0:
        w = np.ones_like(w) / len(w)
    else:
        w /= s
    return w


def _apply_max_weight(w: np.ndarray, max_weight: Optional[float]) -> np.ndarray:
    if max_weight is None:
        return w
    mw = float(max_weight)
    if mw <= 0 or mw >= 1.0:
        return _ensure_long_only(w)
    w = np.minimum(np.asarray(w, dtype=float), mw)
    s = float(w.sum())
    if s <= 0:
        return np.ones_like(w) / len(w)
    return w / s


def _with_cash(weights_assets: np.ndarray, cash: float = 0.0) -> np.ndarray:
    cash = float(cash)
    cash = max(cash, 0.0)
    cash = min(cash, 1.0)
    w_assets = np.asarray(weights_assets, dtype=float)
    w_assets = _ensure_long_only(w_assets)
    w_assets *= (1.0 - cash)
    return np.concatenate([w_assets, np.array([cash], dtype=float)])


def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    t = max(float(temperature), 1e-8)
    z = x / t
    z = z - np.max(z)
    e = np.exp(z)
    s = e.sum()
    return e / s if s > 0 else np.ones_like(x) / len(x)


def _normalize_portfolio_vector(w: np.ndarray, max_weight: Optional[float]) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    w_assets = _apply_max_weight(_ensure_long_only(w[:-1]), max_weight)
    cash = float(np.clip(w[-1], 0.0, 1.0))
    w_assets *= (1.0 - cash)
    return np.concatenate([w_assets, np.array([cash], dtype=float)])


def _safe_train_range(panel: PanelData, start_date: str | pd.Timestamp, end_date: str | pd.Timestamp, lookback: int) -> Optional[tuple[pd.Timestamp, pd.Timestamp]]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    dates = panel.dates
    start_idx = int(np.searchsorted(dates.values, start.to_datetime64(), side="left"))
    end_idx = int(np.searchsorted(dates.values, end.to_datetime64(), side="right")) - 1
    safe_idx = max(start_idx, lookback + 1)
    if safe_idx > end_idx or safe_idx >= len(dates):
        return None
    return pd.Timestamp(dates[safe_idx]), pd.Timestamp(dates[end_idx])


def _find_market_symbol(panel: PanelData) -> str:
    for sym in ["SPY", "VT", "VTI", panel.symbols[0]]:
        if sym in panel.symbols:
            return sym
    return panel.symbols[0]


def _build_market_features(panel: PanelData, t: int, bond_symbols: Sequence[str]) -> np.ndarray:
    t1 = max(t - 1, 0)
    risk_idx = [i for i, s in enumerate(panel.symbols) if s not in set(bond_symbols)]
    bond_idx = [panel.symbol_index(s) for s in bond_symbols if s in panel.symbols]
    if not risk_idx:
        risk_idx = list(range(len(panel.symbols)))

    def _cum_logret(window: int, idx: Sequence[int]) -> np.ndarray:
        s = max(0, t1 - window + 1)
        r = panel.ret[s : t1 + 1][:, idx]
        if r.size == 0:
            return np.zeros(len(idx), dtype=float)
        return np.log1p(r).sum(axis=0)

    def _mean_vol(window: int, idx: Sequence[int]) -> float:
        s = max(0, t1 - window + 1)
        v = panel.vol[s : t1 + 1][:, idx]
        if v.size == 0:
            return 0.0
        return float(v.mean())

    market_sym = _find_market_symbol(panel)
    m_idx = panel.symbol_index(market_sym)
    spy20 = float(_cum_logret(20, [m_idx])[0])
    spy60 = float(_cum_logret(60, [m_idx])[0])
    spy126 = float(_cum_logret(126, [m_idx])[0])

    risk20 = _cum_logret(20, risk_idx)
    breadth20 = float((risk20 > 0).mean()) if len(risk20) else 0.0
    cross_mom20 = float(risk20.mean()) if len(risk20) else 0.0
    cross_mom60 = float(_cum_logret(60, risk_idx).mean()) if risk_idx else 0.0
    risk_vol20 = _mean_vol(20, risk_idx)
    risk_vol60 = _mean_vol(60, risk_idx)

    bond_gap60 = 0.0
    if bond_idx:
        bond_gap60 = float(_cum_logret(60, bond_idx).mean() - _cum_logret(60, risk_idx).mean())

    spy_start = max(0, t1 - 60 + 1)
    px = panel.close[spy_start : t1 + 1, m_idx]
    peak = np.maximum.accumulate(px) if len(px) else np.array([1.0])
    drawdown60 = float(px[-1] / peak.max() - 1.0) if len(px) else 0.0

    return np.array(
        [
            spy20,
            spy60,
            spy126,
            breadth20,
            cross_mom20,
            cross_mom60,
            risk_vol20,
            risk_vol60,
            bond_gap60,
            drawdown60,
        ],
        dtype=float,
    )


def _ridge_fit(X: np.ndarray, Y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    XtX = X.T @ X
    reg = np.eye(X.shape[1], dtype=float) * float(l2)
    reg[0, 0] = 0.0
    return np.linalg.pinv(XtX + reg) @ X.T @ Y


@dataclass
class StrategyContext:
    bond_symbols: List[str]
    max_weight: Optional[float] = 0.25
    allow_cash: bool = True
    rng: Optional[np.random.Generator] = None


class Strategy:
    name: str = "base"

    def reset(self, panel: PanelData, ctx: StrategyContext, seed: Optional[int] = None) -> None:
        if seed is not None:
            ctx.rng = np.random.default_rng(int(seed))

    def fit(
        self,
        panel: PanelData,
        train_start: str | pd.Timestamp,
        train_end: str | pd.Timestamp,
        lookback: int,
        rebalance: str,
        cost_bps: float,
        ctx: StrategyContext,
        seed: Optional[int] = None,
    ) -> None:
        _ = (panel, train_start, train_end, lookback, rebalance, cost_bps, ctx, seed)

    def on_day_end(self, t: int, panel: PanelData, w_current: np.ndarray, daily_ret_assets: np.ndarray) -> None:
        _ = (t, panel, w_current, daily_ret_assets)

    def diagnostics(self) -> Dict[str, Any]:
        return {}

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        raise NotImplementedError


class BuyHoldSPY(Strategy):
    name = "buy_hold_spy"

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        _ = (t, lookback, w_prev)
        n = len(panel.symbols)
        w = np.zeros(n, dtype=float)
        if "SPY" in panel.symbols:
            w[panel.symbol_index("SPY")] = 1.0
        else:
            w[:] = 1.0 / n
        return _with_cash(_apply_max_weight(_ensure_long_only(w), ctx.max_weight), cash=0.0)


class EqualWeight(Strategy):
    name = "equal_weight"

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        _ = (t, lookback, w_prev)
        n = len(panel.symbols)
        w = np.ones(n, dtype=float) / n
        return _with_cash(_apply_max_weight(w, ctx.max_weight), cash=0.0)


class RiskParity(Strategy):
    name = "risk_parity"

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        _ = (lookback, w_prev)
        tt = max(t - 1, 0)
        vol = panel.vol[tt]
        vol = np.clip(vol, 1e-8, None)
        w = 1.0 / vol
        return _with_cash(_apply_max_weight(_ensure_long_only(w), ctx.max_weight), cash=0.0)


class SixtyForty(Strategy):
    name = "sixty_forty"

    def __init__(self, equity_sym: str = "SPY", bond_sym: str = "TLT") -> None:
        self.equity_sym = equity_sym
        self.bond_sym = bond_sym

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        _ = (t, lookback, w_prev)
        n = len(panel.symbols)
        w = np.zeros(n, dtype=float)
        eq = self.equity_sym if self.equity_sym in panel.symbols else panel.symbols[0]
        bond = None
        if self.bond_sym in panel.symbols:
            bond = self.bond_sym
        else:
            for b in ctx.bond_symbols:
                if b in panel.symbols:
                    bond = b
                    break
        if bond is None:
            w[panel.symbol_index(eq)] = 1.0
        else:
            w[panel.symbol_index(eq)] = 0.6
            w[panel.symbol_index(bond)] = 0.4
        return _with_cash(_apply_max_weight(_ensure_long_only(w), ctx.max_weight), cash=0.0)


class MomentumExpert(Strategy):
    name = "expert_momentum"

    def __init__(self, lookback_days: int = 252, top_k: int = 6) -> None:
        self.lb = int(lookback_days)
        self.top_k = int(top_k)

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        _ = (lookback, w_prev)
        n = len(panel.symbols)
        end = t - 1
        start = max(0, end - self.lb + 1)
        if end <= start:
            return _with_cash(_apply_max_weight(np.ones(n) / n, ctx.max_weight), cash=0.0)
        score = np.log1p(panel.ret[start : end + 1]).sum(axis=0)
        idx = np.argsort(score)[::-1][: max(1, min(self.top_k, n))]
        w = np.zeros(n, dtype=float)
        w[idx] = 1.0 / len(idx)
        return _with_cash(_apply_max_weight(_ensure_long_only(w), ctx.max_weight), cash=0.0)


class MeanReversionExpert(Strategy):
    name = "expert_mean_reversion"

    def __init__(self, lookback_days: int = 20, bottom_k: int = 6) -> None:
        self.lb = int(lookback_days)
        self.bottom_k = int(bottom_k)

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        _ = (lookback, w_prev)
        n = len(panel.symbols)
        end = t - 1
        start = max(0, end - self.lb + 1)
        if end <= start:
            return _with_cash(_apply_max_weight(np.ones(n) / n, ctx.max_weight), cash=0.0)
        score = np.log1p(panel.ret[start : end + 1]).sum(axis=0)
        idx = np.argsort(score)[: max(1, min(self.bottom_k, n))]
        w = np.zeros(n, dtype=float)
        w[idx] = 1.0 / len(idx)
        return _with_cash(_apply_max_weight(_ensure_long_only(w), ctx.max_weight), cash=0.0)


class LowVolExpert(Strategy):
    name = "expert_low_vol"

    def __init__(self, lookback_days: int = 60) -> None:
        self.lb = int(lookback_days)

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        _ = (lookback, w_prev)
        end = t - 1
        start = max(0, end - self.lb + 1)
        vol = panel.vol[start : end + 1].mean(axis=0)
        vol = np.clip(vol, 1e-8, None)
        w = 1.0 / vol
        return _with_cash(_apply_max_weight(_ensure_long_only(w), ctx.max_weight), cash=0.0)


class BondTiltExpert(Strategy):
    name = "expert_bond_tilt"

    def __init__(self, vol_lookback_days: int = 60, bond_floor: float = 0.2, bond_ceiling: float = 0.8) -> None:
        self.lb = int(vol_lookback_days)
        self.bond_floor = float(bond_floor)
        self.bond_ceiling = float(bond_ceiling)

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        _ = (lookback, w_prev)
        n = len(panel.symbols)
        bonds = [s for s in ctx.bond_symbols if s in panel.symbols]
        risk = [s for s in panel.symbols if s not in ctx.bond_symbols]
        if len(risk) == 0:
            risk = panel.symbols

        end = t - 1
        start = max(0, end - self.lb + 1)
        if end <= start:
            return _with_cash(_apply_max_weight(np.ones(n) / n, ctx.max_weight), cash=0.0)

        risk_idx = [panel.symbol_index(s) for s in risk]
        market_vol_series = panel.vol[start : end + 1][:, risk_idx].mean(axis=1)
        last_vol = float(market_vol_series[-1])
        pct = float((market_vol_series <= last_vol).mean())
        bond_share = self.bond_floor + (self.bond_ceiling - self.bond_floor) * pct

        w = np.zeros(n, dtype=float)
        if bonds:
            b_idx = [panel.symbol_index(s) for s in bonds]
            b_vol = np.clip(panel.vol[end, b_idx], 1e-8, None)
            b_w = (1.0 / b_vol)
            b_w = b_w / b_w.sum()
            w[b_idx] = bond_share * b_w
        else:
            bond_share = 0.0

        rem = 1.0 - bond_share
        if rem > 0:
            lb_mom = min(126, end - start + 1)
            s2 = max(0, end - lb_mom + 1)
            score = np.log1p(panel.ret[s2 : end + 1]).sum(axis=0)
            score2 = np.full(n, -np.inf)
            score2[risk_idx] = score[risk_idx]
            idx = np.argsort(score2)[::-1]
            top = idx[: max(1, min(6, len(risk_idx)))]
            tmp = np.zeros(n, dtype=float)
            tmp[top] = 1.0 / len(top)
            w += rem * tmp

        return _with_cash(_apply_max_weight(_ensure_long_only(w), ctx.max_weight), cash=0.0)


class CommitteeStatic(Strategy):
    name = "committee_static"

    def __init__(self, expert_names: Sequence[str]) -> None:
        self.expert_names = list(expert_names)
        self.experts: List[Strategy] = []
        self.alpha_history: List[Dict[str, float]] = []

    def reset(self, panel: PanelData, ctx: StrategyContext, seed: Optional[int] = None) -> None:
        super().reset(panel, ctx, seed=seed)
        self.experts = [make_strategy(n) for n in self.expert_names]
        self.alpha_history = []
        for i, e in enumerate(self.experts):
            e.reset(panel, ctx, seed=None if seed is None else seed + 1000 * (i + 1))

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        ws = [e.propose(t, panel, lookback, w_prev, ctx) for e in self.experts]
        alpha = np.ones(len(ws), dtype=float) / len(ws)
        w = np.mean(ws, axis=0)
        row = {"date": str(panel.dates[t].date())}
        row.update({name: float(a) for name, a in zip(self.expert_names, alpha)})
        self.alpha_history.append(row)
        return _normalize_portfolio_vector(w, ctx.max_weight)

    def diagnostics(self) -> Dict[str, Any]:
        return {"committee_weights": pd.DataFrame(self.alpha_history)} if self.alpha_history else {}


class CommitteeDynamic(Strategy):
    name = "committee_dynamic"

    def __init__(self, expert_names: Sequence[str], score_window_rebalances: int = 13, temperature: float = 1.0, prior_strength: float = 1.5) -> None:
        self.expert_names = list(expert_names)
        self.score_window = int(score_window_rebalances)
        self.temperature = float(temperature)
        self.prior_strength = float(prior_strength)
        self.experts: List[Strategy] = []
        self._expert_prev_w: Dict[str, np.ndarray] = {}
        self._expert_equity_period: Dict[str, float] = {}
        self._expert_scores: Dict[str, List[float]] = {}
        self._expert_last_w: Dict[str, np.ndarray] = {}
        self._prior_logits: Dict[str, float] = {n: 0.0 for n in self.expert_names}
        self._train_summary: List[Dict[str, float]] = []
        self._initialized = False
        self.alpha_history: List[Dict[str, float]] = []

    def fit(
        self,
        panel: PanelData,
        train_start: str | pd.Timestamp,
        train_end: str | pd.Timestamp,
        lookback: int,
        rebalance: str,
        cost_bps: float,
        ctx: StrategyContext,
        seed: Optional[int] = None,
    ) -> None:
        train_range = _safe_train_range(panel, train_start, train_end, lookback)
        if train_range is None:
            self._prior_logits = {n: 0.0 for n in self.expert_names}
            self._train_summary = []
            return
        fit_start, fit_end = train_range
        from .backtest import run_backtest
        from .metrics import compute_metrics

        rows: List[Dict[str, float]] = []
        logits: Dict[str, float] = {}
        for i, name in enumerate(self.expert_names):
            expert = make_strategy(name)
            seed_i = None if seed is None else seed + 5000 * (i + 1)
            res = run_backtest(
                panel=panel,
                strategy=expert,
                start_date=fit_start,
                end_date=fit_end,
                lookback=lookback,
                rebalance=rebalance,
                cost_bps=cost_bps,
                ctx=ctx,
                seed=seed_i,
                save_weights=False,
            )
            m = compute_metrics(dates=res.dates, equity=res.equity, net_ret=res.net_ret, turnover=res.turnover, cost=res.cost)
            utility = float(m["sharpe"] + 0.5 * m["sortino"] + 0.25 * m["calmar"] - 2.0 * m["max_drawdown"] - 10.0 * m["cvar_95"])
            logits[name] = utility
            rows.append({"expert": name, **m, "train_utility": utility})
        self._prior_logits = logits
        self._train_summary = rows

    def reset(self, panel: PanelData, ctx: StrategyContext, seed: Optional[int] = None) -> None:
        super().reset(panel, ctx, seed=seed)
        self.experts = [make_strategy(n) for n in self.expert_names]
        for i, e in enumerate(self.experts):
            e.reset(panel, ctx, seed=None if seed is None else seed + 1000 * (i + 1))
        self._expert_prev_w = {}
        self._expert_equity_period = {}
        self._expert_scores = {n: [] for n in self.expert_names}
        self._expert_last_w = {}
        self._initialized = False
        self.alpha_history = []

    def on_day_end(self, t: int, panel: PanelData, w_current: np.ndarray, daily_ret_assets: np.ndarray) -> None:
        _ = (t, panel, w_current)
        if not self._initialized:
            return
        for name, w in self._expert_last_w.items():
            r = float(np.dot(w[:-1], daily_ret_assets))
            self._expert_equity_period[name] *= (1.0 + r)

    def _compute_expert_weights(self, ctx: StrategyContext) -> np.ndarray:
        vals = []
        for n in self.expert_names:
            hist = self._expert_scores.get(n, [])
            hist_score = float(np.mean(hist[-self.score_window :])) if hist else 0.0
            prior = self.prior_strength * float(self._prior_logits.get(n, 0.0))
            vals.append(hist_score + prior)
        x = np.array(vals, dtype=float)
        if ctx.rng is not None:
            x = x + ctx.rng.normal(scale=1e-6, size=x.shape)
        return _softmax(x, temperature=self.temperature)

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        if self._initialized:
            for n in self.expert_names:
                eq = float(self._expert_equity_period.get(n, 1.0))
                self._expert_scores[n].append(float(np.log(eq)))
                self._expert_equity_period[n] = 1.0

        expert_ws = []
        for n, e in zip(self.expert_names, self.experts):
            prev_w = self._expert_prev_w.get(n)
            if prev_w is None:
                prev_w = _with_cash(np.ones(len(panel.symbols)) / len(panel.symbols), cash=0.0)
            w = e.propose(t, panel, lookback, prev_w, ctx)
            w = _normalize_portfolio_vector(w, ctx.max_weight)
            expert_ws.append(w)
            self._expert_prev_w[n] = w

        self._initialized = True
        alpha = self._compute_expert_weights(ctx)
        w_agg = np.tensordot(alpha, np.stack(expert_ws, axis=0), axes=(0, 0))

        for n, w in zip(self.expert_names, expert_ws):
            self._expert_last_w[n] = w
            if n not in self._expert_equity_period:
                self._expert_equity_period[n] = 1.0

        row = {"date": str(panel.dates[t].date())}
        row.update({name: float(a) for name, a in zip(self.expert_names, alpha)})
        self.alpha_history.append(row)
        return _normalize_portfolio_vector(w_agg, ctx.max_weight)

    def diagnostics(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.alpha_history:
            out["committee_weights"] = pd.DataFrame(self.alpha_history)
        if self._train_summary:
            out["train_calibration"] = pd.DataFrame(self._train_summary)
        return out


class CommitteeLearnedAttention(Strategy):
    """Optional supervised extension.

    Fits a lightweight regime-aware gating model on the train window. The model
    predicts expert utilities from market features and converts them into a
    softmax distribution over expert proposals. This keeps the project within a
    simple numpy-only stack while making train/test usage explicit.
    """

    name = "committee_learned_attention"

    def __init__(self, expert_names: Sequence[str], temperature: float = 0.75, ridge_alpha: float = 1e-2, risk_aversion: float = 0.35) -> None:
        self.expert_names = list(expert_names)
        self.temperature = float(temperature)
        self.ridge_alpha = float(ridge_alpha)
        self.risk_aversion = float(risk_aversion)
        self.experts: List[Strategy] = []
        self._coef: Optional[np.ndarray] = None
        self._feature_mean: Optional[np.ndarray] = None
        self._feature_std: Optional[np.ndarray] = None
        self._prior_scores: Optional[np.ndarray] = None
        self.alpha_history: List[Dict[str, float]] = []
        self._train_diag: List[Dict[str, float]] = []

    def fit(
        self,
        panel: PanelData,
        train_start: str | pd.Timestamp,
        train_end: str | pd.Timestamp,
        lookback: int,
        rebalance: str,
        cost_bps: float,
        ctx: StrategyContext,
        seed: Optional[int] = None,
    ) -> None:
        train_range = _safe_train_range(panel, train_start, train_end, lookback)
        if train_range is None:
            self._coef = None
            self._feature_mean = None
            self._feature_std = None
            self._prior_scores = None
            self._train_diag = []
            return
        fit_start, fit_end = train_range
        from .backtest import run_backtest
        from .metrics import compute_metrics

        feature_rows: List[np.ndarray] = []
        expert_ret_list: List[np.ndarray] = []
        diag_rows: List[Dict[str, float]] = []

        for i, name in enumerate(self.expert_names):
            expert = make_strategy(name)
            seed_i = None if seed is None else seed + 7000 * (i + 1)
            res = run_backtest(
                panel=panel,
                strategy=expert,
                start_date=fit_start,
                end_date=fit_end,
                lookback=lookback,
                rebalance=rebalance,
                cost_bps=cost_bps,
                ctx=ctx,
                seed=seed_i,
                save_weights=False,
            )
            expert_ret_list.append(np.asarray(res.net_ret, dtype=float))
            m = compute_metrics(dates=res.dates, equity=res.equity, net_ret=res.net_ret, turnover=res.turnover, cost=res.cost)
            diag_rows.append({"expert": name, **m})
            if not feature_rows:
                date_to_idx = {pd.Timestamp(d): int(np.where(panel.dates == pd.Timestamp(d))[0][0]) for d in res.dates}
                for d in res.dates:
                    feature_rows.append(_build_market_features(panel, date_to_idx[pd.Timestamp(d)], ctx.bond_symbols))

        R = np.column_stack(expert_ret_list)
        X_raw = np.vstack(feature_rows)
        if len(R) != len(X_raw):
            n = min(len(R), len(X_raw))
            R = R[:n]
            X_raw = X_raw[:n]

        trailing_vol = np.zeros_like(R)
        for j in range(R.shape[1]):
            for i in range(R.shape[0]):
                s = max(0, i - 19)
                trailing_vol[i, j] = float(np.std(R[s : i + 1, j], ddof=1)) if i - s >= 1 else abs(float(R[i, j]))
        Y = R - self.risk_aversion * trailing_vol

        mean = X_raw.mean(axis=0)
        std = X_raw.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        X = (X_raw - mean) / std
        X = np.column_stack([np.ones(len(X)), X])
        coef = _ridge_fit(X, Y, l2=self.ridge_alpha)

        self._coef = coef
        self._feature_mean = mean
        self._feature_std = std
        self._prior_scores = Y.mean(axis=0)
        self._train_diag = diag_rows

    def reset(self, panel: PanelData, ctx: StrategyContext, seed: Optional[int] = None) -> None:
        super().reset(panel, ctx, seed=seed)
        self.experts = [make_strategy(n) for n in self.expert_names]
        self.alpha_history = []
        for i, e in enumerate(self.experts):
            e.reset(panel, ctx, seed=None if seed is None else seed + 2000 * (i + 1))

    def _predict_alpha(self, t: int, panel: PanelData, ctx: StrategyContext) -> np.ndarray:
        if self._coef is None or self._feature_mean is None or self._feature_std is None:
            return np.ones(len(self.expert_names), dtype=float) / len(self.expert_names)
        x = _build_market_features(panel, t, ctx.bond_symbols)
        x = (x - self._feature_mean) / self._feature_std
        x = np.concatenate([np.array([1.0], dtype=float), x])
        scores = x @ self._coef
        if self._prior_scores is not None:
            scores = scores + 0.5 * self._prior_scores
        if ctx.rng is not None:
            scores = scores + ctx.rng.normal(scale=1e-6, size=scores.shape)
        return _softmax(scores, temperature=self.temperature)

    def propose(self, t: int, panel: PanelData, lookback: int, w_prev: np.ndarray, ctx: StrategyContext) -> np.ndarray:
        expert_ws = [e.propose(t, panel, lookback, w_prev, ctx) for e in self.experts]
        alpha = self._predict_alpha(t, panel, ctx)
        w = np.tensordot(alpha, np.stack(expert_ws, axis=0), axes=(0, 0))
        row = {"date": str(panel.dates[t].date())}
        row.update({name: float(a) for name, a in zip(self.expert_names, alpha)})
        self.alpha_history.append(row)
        return _normalize_portfolio_vector(w, ctx.max_weight)

    def diagnostics(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.alpha_history:
            out["committee_weights"] = pd.DataFrame(self.alpha_history)
        if self._train_diag:
            out["train_calibration"] = pd.DataFrame(self._train_diag)
        if self._coef is not None:
            cols = ["bias", "spy20", "spy60", "spy126", "breadth20", "cross_mom20", "cross_mom60", "risk_vol20", "risk_vol60", "bond_gap60", "drawdown60"]
            coef_df = pd.DataFrame(self._coef, index=cols, columns=self.expert_names)
            out["gating_coefficients"] = coef_df.reset_index().rename(columns={"index": "feature"})
        return out


def make_strategy(name: str) -> Strategy:
    name = name.strip().lower()
    expert_names = [MomentumExpert.name, MeanReversionExpert.name, LowVolExpert.name, BondTiltExpert.name]
    if name == BuyHoldSPY.name:
        return BuyHoldSPY()
    if name == EqualWeight.name:
        return EqualWeight()
    if name == RiskParity.name:
        return RiskParity()
    if name == SixtyForty.name:
        return SixtyForty()
    if name == MomentumExpert.name:
        return MomentumExpert()
    if name == MeanReversionExpert.name:
        return MeanReversionExpert()
    if name == LowVolExpert.name:
        return LowVolExpert()
    if name == BondTiltExpert.name:
        return BondTiltExpert()
    if name == CommitteeStatic.name:
        return CommitteeStatic(expert_names)
    if name == CommitteeDynamic.name:
        return CommitteeDynamic(expert_names)
    if name == CommitteeLearnedAttention.name:
        return CommitteeLearnedAttention(expert_names)
    raise KeyError(
        f"Unknown strategy '{name}'. Available: "
        f"{[BuyHoldSPY.name, EqualWeight.name, RiskParity.name, SixtyForty.name, MomentumExpert.name, MeanReversionExpert.name, LowVolExpert.name, BondTiltExpert.name, CommitteeStatic.name, CommitteeDynamic.name, CommitteeLearnedAttention.name]}"
    )


def create_strategy(
    name: str,
    symbols: Optional[Sequence[str]] = None,
    bond_symbols: Optional[Sequence[str]] = None,
    max_weight: Optional[float] = None,
    **_: object,
) -> Strategy:
    _ = (symbols, bond_symbols, max_weight)
    return make_strategy(name)
