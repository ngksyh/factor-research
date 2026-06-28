"""
data/fetcher.py

Pulls S&P 500 constituent price data from Yahoo Finance and caches locally
as parquet files so we don't re-download on every run.

Key design decisions:
- Adjusted close prices only (accounts for dividends and splits)
- Monthly frequency: we resample daily data to month-end
- Cache invalidation: if the parquet file exists, use it; otherwise fetch
"""

import os
import pandas as pd
import yfinance as yf

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(DATA_DIR, exist_ok=True)

PRICES_PATH = os.path.join(DATA_DIR, "sp500_monthly_prices.parquet")
TICKERS_PATH = os.path.join(DATA_DIR, "sp500_tickers.csv")

# ------------------------------------------------------------------
# S&P 500 constituent list
# ------------------------------------------------------------------

def get_sp500_tickers() -> list[str]:
    """
    Fetch current S&P 500 constituents from Wikipedia.
    Returns a list of ticker strings e.g. ['AAPL', 'MSFT', ...]
    """
    if os.path.exists(TICKERS_PATH):
        tickers = pd.read_csv(TICKERS_PATH, header=None)[0].tolist()
        print(f"Loaded {len(tickers)} tickers from cache.")
        return tickers

    print("Fetching S&P 500 constituent list from Wikipedia...")
    table = pd.read_html(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        storage_options={"User-Agent": "Mozilla/5.0"}
    )[0]
    # Wikipedia uses '.' in some tickers (e.g. BRK.B); Yahoo uses '-'
    tickers = table["Symbol"].str.replace(".", "-", regex=False).tolist()

    pd.Series(tickers).to_csv(TICKERS_PATH, index=False, header=False)
    print(f"Fetched and cached {len(tickers)} tickers.")
    return tickers


# ------------------------------------------------------------------
# Price data
# ------------------------------------------------------------------

def fetch_prices(
    start: str = "2015-01-01",
    end: str = "2024-12-31",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Returns a DataFrame of monthly adjusted close prices.

    Shape: (months, stocks)
    Index: month-end dates (pandas PeriodIndex converted to timestamp)
    Columns: ticker symbols

    Parameters
    ----------
    start : str
        Start date in 'YYYY-MM-DD' format. Fetch a few years before
        the backtest window to allow factor lookback computation.
    end : str
        End date in 'YYYY-MM-DD' format.
    force_refresh : bool
        If True, ignore cache and re-download.
    """
    if os.path.exists(PRICES_PATH) and not force_refresh:
        prices = pd.read_parquet(PRICES_PATH)
        print(f"Loaded prices from cache: {prices.shape}")
        return prices

    tickers = get_sp500_tickers()

    print(f"Downloading daily prices for {len(tickers)} tickers...")
    print("This will take a few minutes on first run.")

    # yfinance can batch download all tickers at once
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,   # gives adjusted prices directly in 'Close'
        progress=True,
    )

    # raw has MultiIndex columns: (field, ticker)
    # We only want adjusted close
    prices_daily = raw["Close"]

    # Resample to month-end: take the last trading day of each month
    prices_monthly = prices_daily.resample("ME").last()

    # Drop columns (stocks) with more than 20% missing data
    # These are typically recent IPOs or tickers with data issues
    threshold = 0.8
    prices_monthly = prices_monthly.dropna(
        axis=1, thresh=int(threshold * len(prices_monthly))
    )

    # Forward-fill any remaining small gaps (up to 2 months)
    prices_monthly = prices_monthly.ffill(limit=2)

    prices_monthly.to_parquet(PRICES_PATH)
    print(f"Saved prices to cache: {prices_monthly.shape}")
    return prices_monthly


# ------------------------------------------------------------------
# Returns
# ------------------------------------------------------------------

def compute_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute simple monthly returns from price levels.

    r_t = (P_t / P_{t-1}) - 1

    Shape: same as prices, but first row is NaN (no prior month).
    """
    return prices.pct_change()


# ------------------------------------------------------------------
# Quick sanity check
# ------------------------------------------------------------------

if __name__ == "__main__":
    prices = fetch_prices(start="2015-01-01", end="2024-12-31")
    returns = compute_monthly_returns(prices)

    print("\n--- Prices ---")
    print(prices.tail())
    print(f"\nShape: {prices.shape}")

    print("\n--- Returns ---")
    print(returns.tail())
    print(f"\nShape: {returns.shape}")
    print(f"\nDate range: {prices.index[0]} to {prices.index[-1]}")
    print(f"Stocks with complete data: {prices.notna().all().sum()}")
