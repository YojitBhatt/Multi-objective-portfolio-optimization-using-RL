"""Financial performance metrics for portfolio backtesting."""

from typing import Dict
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def compute_metrics(
    portfolio_values: pd.Series,
    turnovers: pd.Series,
    costs: pd.Series,
    risk_free_rate: float = 0.02,
) -> Dict[str, float]:
    """Compute cumulative return, CAGR, volatility, Sharpe, Sortino, Max DD, Calmar, turnover, and costs."""
    vals = portfolio_values.to_numpy(dtype=float)
    if len(vals) < 2:
        raise ValueError("Need at least 2 portfolio value observations.")

    v0, vt = vals[0], vals[-1]
    n = len(vals)
    cum_return = (vt - v0) / v0
    cagr = (vt / v0) ** (TRADING_DAYS / (n - 1)) - 1.0

    daily_rets = np.diff(vals) / vals[:-1]
    ann_vol = float(np.std(daily_rets, ddof=1) * np.sqrt(TRADING_DAYS)) if len(daily_rets) > 1 else 0.0
    mean_ann_ret = float(np.mean(daily_rets) * TRADING_DAYS)
    sharpe = (mean_ann_ret - risk_free_rate) / ann_vol if ann_vol > 1e-12 else 0.0

    downside = daily_rets[daily_rets < 0.0]
    down_vol = float(np.std(downside, ddof=1) * np.sqrt(TRADING_DAYS)) if len(downside) > 1 else 0.0
    sortino = (mean_ann_ret - risk_free_rate) / down_vol if down_vol > 1e-12 else 0.0

    running_max = np.maximum.accumulate(vals)
    drawdowns = (running_max - vals) / running_max
    max_dd = float(np.max(drawdowns))
    calmar = cagr / max_dd if max_dd > 1e-12 else 0.0

    return {
        "Cumulative Return": cum_return,
        "CAGR": cagr,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Annualised Volatility": ann_vol,
        "Max Drawdown": max_dd,
        "Calmar Ratio": calmar,
        "Total Turnover": float(turnovers.sum()),
        "Total Cost (INR)": float(costs.sum()),
        "Final Value (INR)": float(vt),
    }
