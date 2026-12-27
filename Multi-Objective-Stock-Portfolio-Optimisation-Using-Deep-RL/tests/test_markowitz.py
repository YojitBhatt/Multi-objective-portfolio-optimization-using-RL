import numpy as np
import pytest

from portfolio.markowitz import MarkowitzOptimizer


def test_markowitz_weights_valid_and_capped():
    rng = np.random.default_rng(42)
    rets = rng.normal(0.001, 0.015, size=(60, 5))
    opt = MarkowitzOptimizer(max_weight=0.35)
    w = opt.optimize(rets)
    assert np.sum(w) == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= -1e-7)
    assert np.all(w <= 0.35 + 1e-6)


def test_markowitz_fallback_on_short_history():
    rng = np.random.default_rng(7)
    rets = rng.normal(0.001, 0.01, size=(5, 5))
    opt = MarkowitzOptimizer(min_history=20)
    w = opt.optimize(rets)
    assert opt.fallback_count == 1
    assert np.allclose(w, np.full(5, 0.2))
