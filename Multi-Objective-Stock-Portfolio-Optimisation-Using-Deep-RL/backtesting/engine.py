"""Chronological backtesting engine with 10 bps transaction costs and weight drift."""

from dataclasses import dataclass
from typing import Callable, Dict, Optional
import numpy as np
import pandas as pd

from portfolio.baselines import drift_weights, equal_weight_allocation
from portfolio.markowitz import MarkowitzOptimizer


@dataclass
class BacktestResult:
    portfolio_values: pd.Series
    daily_returns: pd.Series
    turnovers: pd.Series
    costs: pd.Series
    weights_history: pd.DataFrame


class BacktestEngine:
    """Evaluates allocation strategies chronologically without look-ahead bias."""

    def __init__(
        self,
        initial_capital: float = 1_000_000.0,
        transaction_cost_rate: float = 0.0010,
    ) -> None:
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")
        if transaction_cost_rate < 0:
            raise ValueError("transaction_cost_rate cannot be negative.")
        self.initial_capital = float(initial_capital)
        self.transaction_cost_rate = float(transaction_cost_rate)

    @staticmethod
    def validate_prices(prices: pd.DataFrame) -> None:
        if prices.empty or len(prices) < 2:
            raise ValueError("Prices must contain at least 2 rows.")
        if prices.isna().any().any():
            raise ValueError("Prices contain NaN values.")
        if (prices <= 0).any().any():
            raise ValueError("Prices must be strictly positive.")

    def run_strategy_weights(
        self,
        prices: pd.DataFrame,
        weight_fn: Callable[[int, np.ndarray], Optional[np.ndarray]],
    ) -> BacktestResult:
        """Run a strategy over prices[0..T-1] where weight_fn(t, drifted_w) returns target weights or None (hold)."""
        self.validate_prices(prices)
        returns_df = prices.pct_change().fillna(0.0)
        returns_mat = returns_df.to_numpy(dtype=float)
        n_days, n_assets = prices.shape

        values = np.zeros(n_days, dtype=float)
        values[0] = self.initial_capital
        turnovers = np.zeros(n_days - 1, dtype=float)
        costs = np.zeros(n_days - 1, dtype=float)
        weights_hist = np.zeros((n_days - 1, n_assets), dtype=float)

        current_w = np.zeros(n_assets, dtype=float)

        for t in range(n_days - 1):
            target = weight_fn(t, current_w)
            if target is None:
                # Hold without rebalancing (e.g., Buy & Hold after day 0)
                target = current_w.copy()
                turnover = 0.0
            else:
                target = np.asarray(target, dtype=float)
                if len(target) != n_assets or not np.isfinite(target).all():
                    raise ValueError("Invalid target weights returned by strategy.")
                if abs(float(np.sum(target)) - 1.0) > 1e-5 or np.any(target < -1e-7):
                    raise ValueError("Target weights must be non-negative and sum to 1.")
                turnover = float(np.sum(np.abs(target - current_w)))

            fee_factor = max(0.0, 1.0 - turnover * self.transaction_cost_rate)
            cost_inr = values[t] * (1.0 - fee_factor)
            gross_ret = float(np.dot(target, returns_mat[t + 1]))
            values[t + 1] = values[t] * fee_factor * (1.0 + gross_ret)

            turnovers[t] = turnover
            costs[t] = cost_inr
            weights_hist[t] = target
            current_w = drift_weights(target, returns_mat[t + 1])

        val_series = pd.Series(values, index=prices.index, name="portfolio_value")
        ret_series = val_series.pct_change().dropna()
        to_series = pd.Series(turnovers, index=prices.index[:-1], name="turnover")
        cost_series = pd.Series(costs, index=prices.index[:-1], name="cost")
        w_df = pd.DataFrame(weights_hist, index=prices.index[:-1], columns=prices.columns)
        return BacktestResult(val_series, ret_series, to_series, cost_series, w_df)

    def run_equal_weight(self, prices: pd.DataFrame) -> BacktestResult:
        n_assets = prices.shape[1]
        ew = equal_weight_allocation(n_assets)
        return self.run_strategy_weights(prices, lambda t, cw: ew)

    def run_buy_and_hold(self, prices: pd.DataFrame) -> BacktestResult:
        n_assets = prices.shape[1]
        ew = equal_weight_allocation(n_assets)
        return self.run_strategy_weights(prices, lambda t, cw: ew if t == 0 else None)

    def run_markowitz(
        self,
        full_prices: pd.DataFrame,
        test_start_idx: int,
        lookback: int = 60,
        rebalance_freq: int = 21,
        max_weight: float = 0.35,
    ) -> BacktestResult:
        """Rolling Markowitz MVO using warm-up returns strictly before each rebalance date."""
        full_returns = full_prices.pct_change().fillna(0.0).to_numpy(dtype=float)
        test_prices = full_prices.iloc[test_start_idx:]
        optimizer = MarkowitzOptimizer(max_weight=max_weight)
        last_w: Dict[str, np.ndarray] = {}

        def weight_fn(t: int, cw: np.ndarray) -> Optional[np.ndarray]:
            if t == 0 or t % rebalance_freq == 0:
                abs_idx = test_start_idx + t
                start = max(1, abs_idx - lookback + 1)
                window = full_returns[start : abs_idx + 1]
                w = optimizer.optimize(window)
                last_w["w"] = w
                return w
            return None

        return self.run_strategy_weights(test_prices, weight_fn)
