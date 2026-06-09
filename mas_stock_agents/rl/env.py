from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

from mas_stock_agents.portfolio.panel import PanelData, load_panel_from_csv


@dataclass
class EnvStep:
    next_state: np.ndarray
    reward: float
    done: bool
    info: Dict[str, float]


class SingleAssetTradingEnv:
    def __init__(self, panel: PanelData, symbol: str, window: int = 30, cost_bps: float = 10.0) -> None:
        self.panel=panel; self.symbol=symbol; self.s_idx=panel.symbols.index(symbol); self.window=int(window); self.cost_bps=float(cost_bps); self.t=self.window; self.position=0.0
    @property
    def state_dim(self)->int: return 2*self.window+4
    def reset(self)->np.ndarray: self.t=self.window; self.position=0.0; return self._state()
    def _state(self)->np.ndarray:
        r=self.panel.ret[self.t-self.window:self.t,self.s_idx]; v=self.panel.vol[self.t-self.window:self.t,self.s_idx]; market=self.panel.ret[self.t-self.window:self.t].mean(axis=1)
        return np.concatenate([r.astype(np.float32), v.astype(np.float32), np.array([self.position, float(r.mean()), float(v.mean()), float(market.mean())], dtype=np.float32)])
    def step(self, action: int)->EnvStep:
        prev=self.position
        if action==0: self.position=0.0
        elif action==2: self.position=1.0
        ret_next=float(self.panel.ret[self.t+1,self.s_idx]) if self.t+1<len(self.panel.dates) else 0.0; cost=self.cost_bps/10000.0*abs(self.position-prev); reward=self.position*ret_next-cost; self.t+=1; done=self.t>=len(self.panel.dates)-2
        return EnvStep(self._state(), reward, done, {'ret_next':ret_next,'cost':cost,'position':self.position})


class MultiAgentTradingEnv:
    def __init__(self, panel: PanelData, symbols: Sequence[str], window: int = 30, cost_bps: float = 10.0, shared_reward: bool = True) -> None:
        self.panel=panel; self.symbols=list(symbols); self.window=int(window); self.cost_bps=float(cost_bps); self.shared_reward=bool(shared_reward); self.t=self.window; self.positions={s:0.0 for s in self.symbols}
    @property
    def obs_dim(self)->int: return 2*self.window+7
    def reset(self)->Dict[str,np.ndarray]: self.t=self.window; self.positions={s:0.0 for s in self.symbols}; return {s:self._obs(s) for s in self.symbols}
    def _obs(self, sym: str)->np.ndarray:
        idx=self.panel.symbols.index(sym); r=self.panel.ret[self.t-self.window:self.t,idx]; v=self.panel.vol[self.t-self.window:self.t,idx]; market=self.panel.ret[self.t-self.window:self.t].mean(axis=1); breadth=(self.panel.ret[self.t-self.window:self.t]>0).mean(axis=1)
        return np.concatenate([r.astype(np.float32), v.astype(np.float32), np.array([self.positions[sym], float(r.mean()), float(v.mean()), float(market.mean()), float(market.std()), float(breadth.mean()), float(np.mean(list(self.positions.values())))], dtype=np.float32)])
    def step(self, actions: Dict[str,int])->Tuple[Dict[str,np.ndarray], Dict[str,float], bool, Dict[str,float]]:
        prev=dict(self.positions); indiv={}; info={}
        for sym,action in actions.items():
            if action==0: self.positions[sym]=0.0
            elif action==2: self.positions[sym]=1.0
            idx=self.panel.symbols.index(sym); ret_next=float(self.panel.ret[self.t+1,idx]) if self.t+1<len(self.panel.dates) else 0.0; cost=self.cost_bps/10000.0*abs(self.positions[sym]-prev[sym]); indiv[sym]=self.positions[sym]*ret_next-cost; info[f'ret_{sym}']=ret_next; info[f'cost_{sym}']=cost
        shared=float(np.mean(list(indiv.values()))) if indiv else 0.0; self.t+=1; done=self.t>=len(self.panel.dates)-2; rewards={s:(shared if self.shared_reward else indiv[s]) for s in self.symbols}; info['shared_reward']=shared; return {s:self._obs(s) for s in self.symbols}, rewards, done, info


def load_env_panel(csv_path: str)->PanelData: return load_panel_from_csv(csv_path)
