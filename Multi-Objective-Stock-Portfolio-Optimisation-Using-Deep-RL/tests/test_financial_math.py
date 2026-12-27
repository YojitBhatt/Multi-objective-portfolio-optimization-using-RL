import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import compute_metrics


def test_compounding_and_cagr_exact():
    dates = pd.bdate_range("2024-01-01", periods=253)
    # 10% total return over 252 steps (1 trading year)
    vals = pd.Series(np.linspace(1_000_000.0, 1_100_000.0, 253), index=dates)
    turnovers = pd.Series(np.zeros(252), index=dates[:-1])
    costs = pd.Series(np.zeros(252), index=dates[:-1])
    m = compute_metrics(vals, turnovers, costs, risk_free_rate=0.02)
    assert m["Cumulative Return"] == pytest.approx(0.10, rel=1e-6)
    assert m["CAGR"] == pytest.approx(0.10, rel=1e-6)
    assert m["Max Drawdown"] == pytest.approx(0.0, abs=1e-9)


def test_max_drawdown_hand_calculated():
    dates = pd.bdate_range("2024-01-01", periods=4)
    vals = pd.Series([100.0, 120.0, 90.0, 110.0], index=dates)
    turnovers = pd.Series([1.0, 0.0, 0.0], index=dates[:-1])
    costs = pd.Series([0.1, 0.0, 0.0], index=dates[:-1])
    m = compute_metrics(vals, turnovers, costs)
    # Peak 120 -> trough 90 => 30/120 = 0.25
    assert m["Max Drawdown"] == pytest.approx(0.25, rel=1e-6)
    assert m["Total Turnover"] == pytest.approx(1.0)
    assert m["Total Cost (INR)"] == pytest.approx(0.1)


def test_sharpe_sortino_calmar_positive():
    dates = pd.bdate_range("2024-01-01", periods=6)
    vals = pd.Series([100.0, 102.0, 101.0, 104.0, 103.0, 108.0], index=dates)
    turnovers = pd.Series([0.5] * 5, index=dates[:-1])
    costs = pd.Series([0.05] * 5, index=dates[:-1])
    m = compute_metrics(vals, turnovers, costs, risk_free_rate=0.02)
    assert m["Sharpe Ratio"] > 0.0
    assert m["Sortino Ratio"] > 0.0
    assert m["Calmar Ratio"] > 0.0
