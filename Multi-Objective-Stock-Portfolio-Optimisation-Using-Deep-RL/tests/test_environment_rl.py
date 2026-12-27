import numpy as np
import pandas as pd
import pytest

from data.collector import generate_demo_market_data
from data.cleaner import clean_price_matrix
from environment.portfolio_env import PortfolioEnv
from regimes.detector import detect_regimes


def _make_env(include_regime: bool = True):
    raw = generate_demo_market_data(start_date="2023-01-01", end_date="2023-06-30", seed=1)
    prices = clean_price_matrix(raw)
    regimes = detect_regimes(prices)
    return PortfolioEnv(prices=prices, regimes=regimes, include_regime=include_regime)


def test_environment_reset_and_dimensions():
    env = _make_env(include_regime=True)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (19,)
    env_nr = _make_env(include_regime=False)
    obs_nr, _ = env_nr.reset(seed=42)
    assert obs_nr.shape == (16,)


def test_environment_step_bounds_and_reward_signs():
    env = _make_env(include_regime=True)
    env.reset(seed=42)
    for action in [
        np.array([5.0, -5.0, -5.0, -5.0, -5.0], dtype=np.float32),
        np.zeros(5, dtype=np.float32),
    ]:
        obs, reward, term, trunc, info = env.step(action)
        w = info["weights"]
        assert np.sum(w) == pytest.approx(1.0, abs=1e-6)
        assert np.all(w >= 0.02 - 1e-7)
        assert np.all(w <= 0.35 + 1e-7)
        assert np.isfinite(reward)
