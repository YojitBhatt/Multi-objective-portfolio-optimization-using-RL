import numpy as np
import pytest
from hypothesis import given, settings
import hypothesis.strategies as st

from portfolio.risk_engine import RiskEngine, project_to_bounded_simplex


def test_bounded_simplex_basic_and_edge_cases():
    for raw in [
        [0.9, 0.05, 0.02, 0.02, 0.01],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [100.0, -50.0, 0.0, np.nan, np.inf],
    ]:
        w = project_to_bounded_simplex(raw, lower_bound=0.02, upper_bound=0.35)
        assert np.sum(w) == pytest.approx(1.0, abs=1e-7)
        assert np.all(w >= 0.02 - 1e-7)
        assert np.all(w <= 0.35 + 1e-7)


def test_infeasible_bounds_raises():
    with pytest.raises(ValueError):
        project_to_bounded_simplex([0.2] * 5, lower_bound=0.25, upper_bound=0.35)
    with pytest.raises(ValueError):
        project_to_bounded_simplex([0.5, 0.5], lower_bound=0.02, upper_bound=0.35)


@settings(max_examples=100)
@given(st.lists(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False), min_size=5, max_size=5))
def test_property_random_portfolios(raw):
    w = project_to_bounded_simplex(raw, lower_bound=0.02, upper_bound=0.35)
    assert abs(float(np.sum(w)) - 1.0) < 1e-6
    assert np.all(w >= 0.02 - 1e-7)
    assert np.all(w <= 0.35 + 1e-7)


def test_turnover_dampening_preserves_constraints():
    engine = RiskEngine(lower_bound=0.02, upper_bound=0.35, dampening_alpha=0.5)
    cur = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    tgt = np.array([0.35, 0.35, 0.15, 0.10, 0.05])
    out = engine.apply(tgt, current_weights=cur)
    assert np.sum(out) == pytest.approx(1.0, abs=1e-6)
    assert np.all(out >= 0.02 - 1e-7)
    assert np.all(out <= 0.35 + 1e-7)
