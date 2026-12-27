"""Classical baseline allocation helpers: Equal Weight and Buy & Hold."""

import numpy as np


def equal_weight_allocation(n_assets: int) -> np.ndarray:
    """Return uniform 1/N allocation vector."""
    if n_assets <= 0:
        raise ValueError("n_assets must be positive.")
    return np.full(n_assets, 1.0 / n_assets, dtype=float)


def drift_weights(weights: np.ndarray, asset_returns: np.ndarray) -> np.ndarray:
    """Update portfolio weights after observing period returns."""
    w = np.asarray(weights, dtype=float)
    r = np.asarray(asset_returns, dtype=float)
    grown = w * (1.0 + r)
    total = np.sum(grown)
    if total <= 0.0 or not np.isfinite(total):
        return equal_weight_allocation(len(w))
    return grown / total
