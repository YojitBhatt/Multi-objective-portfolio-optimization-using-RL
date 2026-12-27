import numpy as np
import pandas as pd
import pytest

from backtesting.engine import BacktestEngine
from environment.portfolio_env import PortfolioEnv


def test_env_and_backtester_full_trajectory_parity():
    dates = pd.bdate_range("2024-01-01", periods=35)
    rng = np.random.default_rng(123)
    rets = rng.normal(0.001, 0.01, size=(35, 5))
    prices = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=["A", "B", "C", "D", "E"])

    env = PortfolioEnv(prices=prices, include_regime=False, initial_capital=1_000_000.0, transaction_cost_rate=0.0010, cov_window=20)
    obs, _ = env.reset()
    action = np.array([1.0, 0.5, 0.0, -0.5, -1.0], dtype=np.float32)

    env_vals = [env.portfolio_value]
    done = False
    while not done:
        _, _, done, _, info = env.step(action)
        env_vals.append(info["portfolio_value"])

    test_prices = prices.iloc[env.start_idx :]
    engine = BacktestEngine(initial_capital=1_000_000.0, transaction_cost_rate=0.0010)
    w_fixed = env._action_to_weights(action)
    bt_res = engine.run_strategy_weights(test_prices, lambda t, cw: w_fixed)

    assert np.allclose(env_vals, bt_res.portfolio_values.to_numpy(dtype=float), rtol=1e-9)
