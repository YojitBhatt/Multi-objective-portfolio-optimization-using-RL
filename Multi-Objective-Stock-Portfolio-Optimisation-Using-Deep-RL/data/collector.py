"""Historical market data collector using yfinance with explicit opt-in demo fallback."""

from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd

DEFAULT_TICKERS: List[str] = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
DEFAULT_START_DATE = "2016-01-01"
RAW_DATA_PATH = Path("data/raw/market_data.csv")


def generate_demo_market_data(
    tickers: Optional[List[str]] = None,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = "2026-11-25",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic demo OHLCV data (opt-in only for offline demos)."""
    tickers = tickers or DEFAULT_TICKERS
    dates = pd.bdate_range(start=start_date, end=end_date)
    rng = np.random.default_rng(seed)
    n_days = len(dates)

    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Adj Close", "Volume"], tickers],
        names=["Price", "Ticker"],
    )
    data = np.zeros((n_days, len(columns)), dtype=float)
    df = pd.DataFrame(data, index=dates, columns=columns)
    df.index.name = "Date"

    for i, ticker in enumerate(tickers):
        drift = 0.0005 + i * 0.0001
        vol = 0.015 + i * 0.002
        rets = rng.normal(drift, vol, size=n_days)
        close = 100.0 * np.exp(np.cumsum(rets))
        df[("Close", ticker)] = close
        df[("Adj Close", ticker)] = close
        df[("Open", ticker)] = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        df[("High", ticker)] = np.maximum(df[("Open", ticker)], close) * (
            1.0 + np.abs(rng.normal(0.0, 0.005, size=n_days))
        )
        df[("Low", ticker)] = np.minimum(df[("Open", ticker)], close) * (
            1.0 - np.abs(rng.normal(0.0, 0.005, size=n_days))
        )
        df[("Volume", ticker)] = rng.integers(10_000_000, 80_000_000, size=n_days)

    return df


def collect_market_data(
    tickers: Optional[List[str]] = None,
    start_date: str = DEFAULT_START_DATE,
    end_date: Optional[str] = None,
    output_path: Path = RAW_DATA_PATH,
    allow_synthetic: bool = False,
) -> pd.DataFrame:
    """Download OHLCV data via yfinance and cache to CSV.

    Refuses to silently substitute synthetic data unless allow_synthetic=True.
    """
    tickers = tickers or DEFAULT_TICKERS
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import yfinance as yf

        df = yf.download(
            tickers,
            start=start_date,
            end=end_date,
            auto_adjust=False,
            progress=False,
            group_by="column",
        )
        if df is None or df.empty:
            raise RuntimeError("yfinance returned an empty DataFrame.")
    except Exception as exc:
        if not allow_synthetic:
            raise RuntimeError(
                f"Failed to download market data for {tickers} and synthetic fallback is disabled: {exc}"
            ) from exc
        df = generate_demo_market_data(tickers=tickers, start_date=start_date)

    df.to_csv(output_path)
    return df


if __name__ == "__main__":
    collect_market_data()
