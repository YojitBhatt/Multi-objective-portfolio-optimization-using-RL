"""Bounded-simplex projection and RiskEngine with turnover dampening."""

import numpy as np


def project_to_bounded_simplex(
    raw_weights: np.ndarray,
    lower_bound: float = 0.02,
    upper_bound: float = 0.35,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> np.ndarray:
    """Project raw weights onto {w: sum(w) == 1, lower_bound <= w_i <= upper_bound} via bisection."""
    w_arr = np.asarray(raw_weights, dtype=float)
    if w_arr.ndim != 1 or len(w_arr) == 0:
        raise ValueError("raw_weights must be a non-empty 1D array.")

    n = len(w_arr)
    if lower_bound < 0.0 or lower_bound > upper_bound:
        raise ValueError("Invalid bounds: must satisfy 0 <= lower_bound <= upper_bound.")
    if n * lower_bound > 1.0 + 1e-9 or n * upper_bound < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible bounded simplex for n={n} with bounds [{lower_bound}, {upper_bound}]."
        )

    w_raw = np.nan_to_num(w_arr, nan=1.0 / n, posinf=upper_bound, neginf=lower_bound)
    low = float(np.min(w_raw) - upper_bound)
    high = float(np.max(w_raw) - lower_bound)
    mid = 0.0

    for _ in range(max_iter):
        mid = (low + high) / 2.0
        w = np.clip(w_raw - mid, lower_bound, upper_bound)
        s = float(np.sum(w))
        if abs(s - 1.0) < tol:
            break
        if s > 1.0:
            low = mid
        else:
            high = mid

    w = np.clip(w_raw - mid, lower_bound, upper_bound)
    # Final tiny adjustment on non-saturated entries if needed
    diff = 1.0 - float(np.sum(w))
    if abs(diff) > 1e-12:
        free = (w > lower_bound + 1e-12) & (w < upper_bound - 1e-12)
        if np.any(free):
            w[free] += diff / np.sum(free)
            w = np.clip(w, lower_bound, upper_bound)
    return w


class RiskEngine:
    """Enforces bounded-simplex constraints, turnover dampening, and post-conditions."""

    def __init__(
        self,
        lower_bound: float = 0.02,
        upper_bound: float = 0.35,
        dampening_alpha: float = 1.0,
    ) -> None:
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.dampening_alpha = dampening_alpha

    def apply(
        self,
        target_weights: np.ndarray,
        current_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Project target weights and optionally dampen turnover toward current_weights."""
        projected = project_to_bounded_simplex(
            target_weights,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )
        if current_weights is not None and self.dampening_alpha < 1.0:
            cur = project_to_bounded_simplex(
                current_weights,
                lower_bound=self.lower_bound,
                upper_bound=self.upper_bound,
            )
            blended = (1.0 - self.dampening_alpha) * cur + self.dampening_alpha * projected
            projected = project_to_bounded_simplex(
                blended,
                lower_bound=self.lower_bound,
                upper_bound=self.upper_bound,
            )

        assert abs(float(np.sum(projected)) - 1.0) < 1e-6, "Weights must sum to 1."
        assert np.all(projected >= self.lower_bound - 1e-7), "Lower bound violated."
        assert np.all(projected <= self.upper_bound + 1e-7), "Upper bound violated."
        return projected
