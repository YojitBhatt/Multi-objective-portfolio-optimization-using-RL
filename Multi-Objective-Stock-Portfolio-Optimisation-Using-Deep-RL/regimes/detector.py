"""Causal rule-based market regime detector."""

from pathlib import Path
import numpy as np
import pandas as pd

CLEAN_DATA_PATH = Path("data/processed/clean_prices.csv")
REGIMES_PATH = Path("data/features/market_regimes.csv")
TRADING_DAYS = 252

REGIME_IDS = {
    "UNCLASSIFIED": -1,
    "BULL": 0,
    "BEAR": 1,
    "HIGH_VOLATILITY": 2,
}


def detect_regimes(prices: pd.DataFrame, min_periods: int = 60) -> pd.DataFrame:
    """Classify each trading day into BULL, BEAR, HIGH_VOLATILITY, or UNCLASSIFIED.

    Strictly causal: volatility threshold at date t is the 75th percentile of
    average volatility observed strictly before t (shifted expanding quantile).
    """
    if prices.empty:
        raise ValueError("Prices DataFrame is empty.")

    returns = prices.pct_change()
    vol_20d = returns.rolling(window=20, min_periods=20).std() * np.sqrt(TRADING_DAYS)
    mom_20d = prices.pct_change(periods=20)
    sma50 = prices.rolling(window=50, min_periods=50).mean()
    sma50_ratio = prices / sma50

    avg_volatility = vol_20d.mean(axis=1)
    avg_momentum = mom_20d.mean(axis=1)
    avg_sma50_ratio = sma50_ratio.mean(axis=1)

    expanding_vol_threshold = (
        avg_volatility.shift(1)
        .expanding(min_periods=min_periods)
        .quantile(0.75)
    )

    regimes = []
    regime_ids = []
    for mom, sma_r, vol, thresh in zip(
        avg_momentum, avg_sma50_ratio, avg_volatility, expanding_vol_threshold
    ):
        if pd.isna(thresh) or pd.isna(vol) or pd.isna(mom) or pd.isna(sma_r):
            label = "UNCLASSIFIED"
        elif vol > thresh:
            label = "HIGH_VOLATILITY"
        elif mom > 0.0 and sma_r > 1.0:
            label = "BULL"
        elif mom < 0.0 and sma_r < 1.0:
            label = "BEAR"
        else:
            label = "UNCLASSIFIED"
        regimes.append(label)
        regime_ids.append(REGIME_IDS[label])

    return pd.DataFrame(
        {
            "avg_momentum": avg_momentum,
            "avg_sma50_ratio": avg_sma50_ratio,
            "avg_volatility": avg_volatility,
            "vol_threshold": expanding_vol_threshold,
            "regime": regimes,
            "regime_id": regime_ids,
        },
        index=prices.index,
    )


def detect_and_save(
    clean_path: Path = CLEAN_DATA_PATH,
    output_path: Path = REGIMES_PATH,
) -> pd.DataFrame:
    """Load clean_prices.csv, detect regimes causally, and save market_regimes.csv."""
    prices = pd.read_csv(clean_path, index_col=0, parse_dates=True)
    df = detect_regimes(prices)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)
    return df


if __name__ == "__main__":
    detect_and_save()
