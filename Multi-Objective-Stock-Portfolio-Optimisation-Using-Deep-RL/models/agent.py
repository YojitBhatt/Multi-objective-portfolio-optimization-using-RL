"""Deterministic inference wrapper for trained PPO portfolio policies."""

from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

from portfolio.risk_engine import project_to_bounded_simplex


class PPOAgent:
    """Loads a saved SB3 PPO model and outputs bounded-simplex portfolio weights."""

    def __init__(
        self,
        model_path: str | Path,
        lower_bound: float = 0.02,
        upper_bound: float = 0.35,
    ) -> None:
        self.model_path = Path(model_path)
        self.model = PPO.load(str(self.model_path), device="cpu")
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

    def predict_weights(
        self,
        observation: np.ndarray,
        upper_bound: float | None = None,
    ) -> np.ndarray:
        """Predict deterministic action logits and project to bounded simplex."""
        action, _ = self.model.predict(observation, deterministic=True)
        a = np.asarray(action, dtype=float)
        a_shifted = a - np.max(a)
        exp_a = np.exp(a_shifted)
        raw = exp_a / np.sum(exp_a)
        cap = self.upper_bound if upper_bound is None else upper_bound
        return project_to_bounded_simplex(
            raw, lower_bound=self.lower_bound, upper_bound=cap
        )
