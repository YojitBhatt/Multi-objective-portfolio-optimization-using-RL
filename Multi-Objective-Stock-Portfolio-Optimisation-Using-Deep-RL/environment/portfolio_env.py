"""Custom Gymnasium portfolio rebalancing environment (strictly non-anticipative)."""

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

from portfolio.baselines import drift_weights, equal_weight_allocation
from portfolio.risk_engine import project_to_bounded_simplex


class PortfolioEnv(gym.Env):
    """Multi-objective portfolio rebalancing MDP environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices: pd.DataFrame,
        regimes: Optional[pd.DataFrame] = None,
        include_regime: bool = True,
        initial_capital: float = 1_000_000.0,
        transaction_cost_rate: float = 0.0010,
        lambda_risk: float = 1.0,
        lambda_cost: float = 0.5,
        lower_bound: float = 0.02,
        upper_bound: float = 0.35,
        cov_window: int = 20,
    ) -> None:
        super().__init__()
        self.prices = prices.copy()
        self.n_assets = self.prices.shape[1]
        self.returns_df = self.prices.pct_change().fillna(0.0)
        self.returns_matrix = self.returns_df.to_numpy(dtype=float)
        self.vol_matrix = (
            self.returns_df.rolling(window=cov_window, min_periods=1)
            .std()
            .fillna(0.0)
            * np.sqrt(252.0)
        ).to_numpy(dtype=float)

        self.include_regime = include_regime
        self.regimes = regimes
        self.initial_capital = float(initial_capital)
        self.transaction_cost_rate = float(transaction_cost_rate)
        self.lambda_risk = float(lambda_risk)
        self.lambda_cost = float(lambda_cost)
        self.lower_bound = float(lower_bound)
        self.upper_bound = float(upper_bound)
        self.cov_window = int(cov_window)

        self.start_idx = max(cov_window, 1)
        self.end_idx = len(self.prices) - 2
        if self.end_idx <= self.start_idx:
            raise ValueError("Price series is too short for PortfolioEnv.")

        obs_dim = (3 * self.n_assets + 1) + (3 if self.include_regime else 0)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self.n_assets,), dtype=np.float32
        )

        self.current_step = self.start_idx
        self.portfolio_value = self.initial_capital
        self.current_weights = np.zeros(self.n_assets, dtype=float)
        self.cash_ratio = 1.0

    def _action_to_weights(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=float)
        a_shifted = a - np.max(a)
        exp_a = np.exp(a_shifted)
        raw_weights = exp_a / np.sum(exp_a)
        return project_to_bounded_simplex(
            raw_weights,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

    def _regime_one_hot(self, idx: int) -> np.ndarray:
        vec = np.zeros(3, dtype=float)
        if self.regimes is None:
            return vec
        date = self.prices.index[idx]
        if date in self.regimes.index:
            rid = int(self.regimes.loc[date, "regime_id"])
            if rid in (0, 1, 2):
                vec[rid] = 1.0
        return vec

    def _get_obs(self) -> np.ndarray:
        t = self.current_step
        r_t = self.returns_matrix[t]
        sigma_t = self.vol_matrix[t]
        parts = [r_t, sigma_t]
        if self.include_regime:
            parts.append(self._regime_one_hot(t))
        parts.append(self.current_weights)
        parts.append(np.array([self.cash_ratio], dtype=float))
        return np.concatenate(parts).astype(np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.current_step = self.start_idx
        self.portfolio_value = self.initial_capital
        self.current_weights = np.zeros(self.n_assets, dtype=float)
        self.cash_ratio = 1.0
        return self._get_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        t = self.current_step
        target = self._action_to_weights(action)
        turnover = float(np.sum(np.abs(target - self.current_weights)))
        fee_factor = max(0.0, 1.0 - turnover * self.transaction_cost_rate)

        # Earn return from t -> t+1 strictly after choosing target at t
        gross = float(np.dot(target, self.returns_matrix[t + 1]))
        next_value = self.portfolio_value * fee_factor * (1.0 + gross)
        net_return = (next_value / self.portfolio_value) - 1.0

        start_cov = max(0, t - self.cov_window + 1)
        recent_returns = self.returns_matrix[start_cov : t + 1]
        if len(recent_returns) >= 2:
            cov = np.cov(recent_returns, rowvar=False)
            variance = float(target @ cov @ target)
        else:
            variance = 0.0

        reward = float(
            100.0 * net_return
            - self.lambda_risk * variance * 1000.0
            - self.lambda_cost * turnover
        )

        self.portfolio_value = next_value
        self.current_weights = drift_weights(target, self.returns_matrix[t + 1])
        self.cash_ratio = 0.0
        self.current_step += 1

        terminated = self.current_step > self.end_idx
        obs = self._get_obs() if not terminated else self._get_obs()
        info = {
            "portfolio_value": self.portfolio_value,
            "turnover": turnover,
            "net_return": net_return,
            "variance": variance,
            "weights": target,
        }
        return obs, reward, terminated, False, info
