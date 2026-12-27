import numpy as np
import pandas as pd

from regimes.detector import detect_regimes


def test_future_shock_does_not_change_past_regimes():
    dates = pd.bdate_range("2023-01-01", periods=140)
    rng = np.random.default_rng(99)
    rets = rng.normal(0.0005, 0.01, size=(140, 5))
    prices = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=["A", "B", "C", "D", "E"])

    base_regimes = detect_regimes(prices, min_periods=60)

    # Inject a massive shock in the last 20 days
    shocked = prices.copy()
    shocked.iloc[-20:] = shocked.iloc[-20:] * 0.4
    shocked_regimes = detect_regimes(shocked, min_periods=60)

    # Compare all rows strictly before the shock (including post-warmup rows)
    cutoff = 120
    assert (base_regimes["regime"].iloc[:cutoff] == shocked_regimes["regime"].iloc[:cutoff]).all()
    assert np.allclose(
        base_regimes["vol_threshold"].iloc[:cutoff].to_numpy(dtype=float),
        shocked_regimes["vol_threshold"].iloc[:cutoff].to_numpy(dtype=float),
        equal_nan=True,
    )
