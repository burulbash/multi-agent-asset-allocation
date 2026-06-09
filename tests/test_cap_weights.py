from __future__ import annotations

import numpy as np
import pytest

from mas_stock_agents.ml.backtesting.accounting import cap_weights


def test_saturated_vector_projects_to_capped_simplex() -> None:
    w = cap_weights(np.array([1, 0, 0, 0, 0, 0]), max_weight=0.25, normalize_to_full_exposure=True)
    assert np.isclose(w.sum(), 1.0)
    assert w.max() <= 0.25 + 1e-12


def test_diversified_weights_are_stable() -> None:
    raw = np.array([0.25, 0.25, 0.25, 0.25])
    w = cap_weights(raw, max_weight=0.4, normalize_to_full_exposure=True)
    assert np.allclose(w, raw)


def test_zero_vector_returns_equal_weight() -> None:
    w = cap_weights(np.zeros(4), max_weight=0.4, normalize_to_full_exposure=True)
    assert np.allclose(w, np.ones(4) / 4)


def test_infeasible_cap_is_explicit() -> None:
    with pytest.raises(ValueError):
        cap_weights(np.ones(3), max_weight=0.2, normalize_to_full_exposure=True)


def test_cash_aware_mode_does_not_renormalize() -> None:
    w = cap_weights(np.array([0.3, 0.2, 0.0]), max_weight=0.5, normalize_to_full_exposure=False)
    assert np.isclose(w.sum(), 0.5)
