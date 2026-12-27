"""Financial feature engineering and strictly causal covariance helpers."""

from pathlib import Path
import numpy as np
import pandas as pd

CLEAN_DATA_PATH = Path("data/processed/clean_prices.csv")
FEATURES_PATH = Path("data/features/portfolio_features.csv")
TRADING_DAYS = 252


def compute_features(prices: pd.DataFrame, drop_warmup: bool = True) -> pd.DataFrame:
    """Compute 7 feature families x N assets (35 columns for 5 assets) using past data only."""
    if prices.empty:
        raise ValueError("Prices DataFrame is empty.")

    returns = prices.pct_change()
    feature_frames = {}

    for col in prices.columns:
        r = returns[col]
        p = prices[col]
        feature_frames[f"{col}_ret_1d"] = r
        feature_frames[f"{col}_vol_20d"] = r.rolling(window=20, min_periods=20).std() * np.sqrt(TRADING_DAYS)
        feature_frames[f"{col}_vol_60d"] = r.rolling(window=60, min_periods=60).std() * np.sqrt(TRADING_DAYS)
        feature_frames[f"{col}_mom_20d"] = p.pct_change(periods=20)
        feature_frames[f"{col}_mom_60d"] = p.pct_change(periods=60)
        sma50 = p.rolling(window=50, min_periods=50).mean()
        sma200 = p.rolling(window=200, min_periods=200).mean()
        feature_frames[f"{col}_sma50_ratio"] = p / sma50
        feature_frames[f"{col}_sma200_ratio"] = p / sma200

    features = pd.DataFrame(feature_frames, index=prices.index)
    if drop_warmup:
        features = features.dropna(how="any")
    return features


def as_of_covariance(returns: pd.DataFrame, as_of_idx: int, window: int = 20) -> np.ndarray:
    """Compute sample covariance matrix using strictly returns up to as_of_idx."""
    start = max(0, as_of_idx - window + 1)
    slice_df = returns.iloc[start : as_of_idx + 1]
    if len(slice_df) < 2:
        return np.eye(returns.shape[1]) * 1e-4
    return np.cov(slice_df.to_numpy(dtype=float), rowvar=False)


def as_of_correlation(returns: pd.DataFrame, as_of_idx: int, window: int = 60) -> np.ndarray:
    """Compute correlation matrix using strictly returns up to as_of_idx."""
    start = max(0, as_of_idx - window + 1)
    slice_df = returns.iloc[start : as_of_idx + 1]
    if len(slice_df) < 2:
        return np.eye(returns.shape[1])
    return slice_df.corr().fillna(0.0).to_numpy(dtype=float)


def build_and_save_features(
    clean_path: Path = CLEAN_DATA_PATH,
    output_path: Path = FEATURES_PATH,
) -> pd.DataFrame:
    """Load clean_prices.csv, engineer 35 features, and save portfolio_features.csv."""
    prices = pd.read_csv(clean_path, index_col=0, parse_dates=True)
    features = compute_features(prices, drop_warmup=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path)
    return features


if __name__ == "__main__":
    build_and_save_features()
