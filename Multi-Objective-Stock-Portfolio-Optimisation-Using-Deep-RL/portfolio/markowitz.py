"""Markowitz Mean-Variance Optimization (maximum Sharpe ratio) with SLSQP."""

import logging
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from portfolio.baselines import equal_weight_allocation

logger = logging.getLogger(__name__)
TRADING_DAYS = 252


class MarkowitzOptimizer:
    """Long-only Markowitz MVO with upper concentration cap and logged 1/N fallback."""

    def __init__(
        self,
        risk_free_rate: float = 0.02,
        max_weight: float = 0.35,
        min_weight: float = 0.0,
        reg_eps: float = 1e-5,
        min_history: int = 20,
    ) -> None:
        self.risk_free_rate = risk_free_rate
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.reg_eps = reg_eps
        self.min_history = min_history
        self.fallback_count = 0

    def optimize(self, returns_window: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute Sharpe-maximizing weights from a lookback window of daily returns."""
        arr = np.asarray(returns_window, dtype=float)
        if arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError("returns_window must be a 2D non-empty array.")

        n_obs, n_assets = arr.shape
        if n_obs < self.min_history or not np.isfinite(arr).all():
            self.fallback_count += 1
            logger.warning("Insufficient or non-finite history (%d obs); falling back to 1/N.", n_obs)
            return equal_weight_allocation(n_assets)

        if n_assets * self.max_weight < 1.0 - 1e-9 or n_assets * self.min_weight > 1.0 + 1e-9:
            raise ValueError("Infeasible weight bounds for Markowitz optimization.")

        mu = np.mean(arr, axis=0) * TRADING_DAYS
        cov = np.cov(arr, rowvar=False) * TRADING_DAYS + self.reg_eps * np.eye(n_assets)

        def neg_sharpe(w: np.ndarray) -> float:
            port_ret = float(np.dot(w, mu))
            port_vol = float(np.sqrt(max(1e-12, float(w @ cov @ w))))
            return -(port_ret - self.risk_free_rate) / port_vol

        init_w = equal_weight_allocation(n_assets)
        bounds = [(self.min_weight, self.max_weight) for _ in range(n_assets)]
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        res = minimize(
            neg_sharpe,
            init_w,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-9},
        )

        if not res.success or not np.isfinite(res.x).all():
            self.fallback_count += 1
            logger.warning("Markowitz SLSQP failed (%s); falling back to 1/N.", res.message)
            return equal_weight_allocation(n_assets)

        w = np.clip(res.x, self.min_weight, self.max_weight)
        w = w / np.sum(w)
        return w
