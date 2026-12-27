import numpy as np
import pandas as pd
import pytest

from backtesting.engine import BacktestEngine


def test_day_one_forward_return_and_cost_before_return():
    dates = pd.bdate_range("2024-01-01", periods=3)
    # Asset A rises 10% on day 1, Asset B stays flat
    prices = pd.DataFrame({"A": [100.0, 110.0, 110.0], "B": [100.0, 100.0, 100.0]}, index=dates)
    engine = BacktestEngine(initial_capital=1000.0, transaction_cost_rate=0.001)
    res = engine.run_buy_and_hold(prices)
    # Day 0: turnover = 0.5 + 0.5 = 1.0 -> fee_factor = 0.999 -> gross = 0.5*0.10 = 0.05
    expected_day1 = 1000.0 * 0.999 * 1.05
    assert res.portfolio_values.iloc[1] == pytest.approx(expected_day1, rel=1e-9)
    assert res.turnovers.iloc[1] == pytest.approx(0.0, abs=1e-12)
