from __future__ import annotations

from typing import Any, Dict, List

from mas_stock_agents.market.types import Order


class Agent:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id

    def on_step(
        self,
        t: int,
        obs: Dict[str, Dict[str, float]],
        portfolio: Dict[str, Any],
        history: Dict[str, Any],
    ) -> List[Order]:
        raise NotImplementedError
