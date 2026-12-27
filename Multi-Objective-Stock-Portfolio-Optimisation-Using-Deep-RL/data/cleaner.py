"""Data cleaning and validation for historical market prices."""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

RAW_DATA_PATH = Path("data/raw/market_data.csv")
CLEAN_DATA_PATH = Path("data/processed/clean_prices.csv")


def clean_price_matrix(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Sort chronologically, drop duplicate dates, causal forward-fill, and validate prices."""
    if raw_df.empty:
        raise ValueError("Input price DataFrame is empty.")

    if isinstance(raw_df.columns, pd.MultiIndex):
        if "Adj Close" in raw_df.columns.get_level_values(0):
            prices = raw_df["Adj Close"].copy()
        elif "Close" in raw_df.columns.get_level_values(0):
            prices = raw_df["Close"].copy()
        else:
            raise ValueError("MultiIndex DataFrame must contain 'Adj Close' or 'Close'.")
    else:
        prices = raw_df.copy()

    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices = prices[~prices.index.duplicated(keep="first")]

    # Causal forward-fill only (no back-fill to prevent look-ahead bias)
    prices = prices.ffill()
    prices = prices.dropna(how="any")

    if prices.empty:
        raise ValueError("No valid rows remaining after causal cleaning.")
    if prices.isna().any().any():
        raise ValueError("NaN values remain in cleaned prices.")
    if not np.isfinite(prices.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values detected in cleaned prices.")
    if (prices <= 0).any().any():
        raise ValueError("Non-positive prices detected in cleaned prices.")

    prices.index.name = "Date"
    return prices


def clean_and_save(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = CLEAN_DATA_PATH,
    raw_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Load raw CSV (or provided DataFrame), clean it, and save clean_prices.csv."""
    if raw_df is None:
        raw_df = pd.read_csv(raw_path, header=[0, 1], index_col=0, parse_dates=True)
    clean_df = clean_price_matrix(raw_df)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_path)
    return clean_df


if __name__ == "__main__":
    clean_and_save()
