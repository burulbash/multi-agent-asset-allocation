from __future__ import annotations

from mas_stock_agents.ml.config import ResultType
from mas_stock_agents.ml.registry import default_registry


def test_every_registered_method_has_explicit_metadata() -> None:
    registry = default_registry()
    assert registry.methods
    for meta in registry.methods.values():
        assert isinstance(meta.result_type, ResultType)
        assert isinstance(meta.uses_test_for_selection, bool)


def test_diagnostic_is_not_clean() -> None:
    registry = default_registry()
    assert "expost_policy_blend_diagnostic" not in registry.clean_names()
    assert registry.require("expost_policy_blend_diagnostic").uses_test_for_selection
