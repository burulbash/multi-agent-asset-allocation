from __future__ import annotations

import numpy as np

from mas_stock_agents.ml.backtesting.accounting import cap_weights


def normalize_allocation(raw: np.ndarray, max_weight: float, fully_invested: bool) -> np.ndarray:
    return cap_weights(raw, max_weight=max_weight, normalize_to_full_exposure=fully_invested)
