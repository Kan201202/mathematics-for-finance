import yfinance as yf
import pandas as pd
import numpy as np
import os

CACHE_PATH = "data/prices.csv"

UNIVERSE = ['XLF', 'XLK', 'XLV', 'XLE', 'XLI', 'XLP', 'XLU', 'XLY']

def download_prices(tickers=UNIVERSE, start="2018-01-01", end="2024-01-01", use_cache=True):
    if use_cache and os.path.exists(CACHE_PATH):
        return pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    raw = raw.dropna()
    os.makedirs("data", exist_ok=True)
    raw.to_csv(CACHE_PATH)
    return raw

def get_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()

def get_spread(prices: pd.DataFrame, t1: str, t2: str, hedge_ratio: float) -> pd.Series:
    return prices[t1] - hedge_ratio * prices[t2]