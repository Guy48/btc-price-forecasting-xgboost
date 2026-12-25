"""
Feature engineering shared by the regression and classification models.

Two rules keep the features honest and useful:

1. No look-ahead: the features on day t use only data up to and including
   day t. Day t's candle is complete when we predict day t+1, so this is
   information we would really have at prediction time.
2. Scale-free: every price-based feature is a ratio or a return (for example
   "close is 3% above its 20-day average") instead of a raw price. Tree models
   cannot predict values outside the range they were trained on, so features
   and targets in dollars break as soon as Bitcoin reaches a new price level.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DAILY_DATA = DATA_DIR / "BTCUSDT_1d.csv"


def load_candles(csv_path: Path = DAILY_DATA) -> pd.DataFrame:
    """Load a candles CSV (from download_data.py) as OHLCV columns indexed by date."""
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["open_time"], unit="s")
    return df.set_index("date").sort_index()[["open", "high", "low", "close", "volume"]]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Technical indicators for every day, using only past and current data."""
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    features = pd.DataFrame(index=df.index)

    # Trend: how far the price is from its moving averages
    for window in [5, 10, 20, 50, 100, 200]:
        features[f"close_vs_ma{window}"] = close / close.rolling(window).mean() - 1
    for span in [12, 26, 50]:
        features[f"close_vs_ema{span}"] = close / close.ewm(span=span, adjust=False).mean() - 1

    # MACD, as a fraction of the price
    macd = (close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()) / close
    signal = macd.ewm(span=9, adjust=False).mean()
    features["macd"] = macd
    features["macd_signal"] = signal
    features["macd_hist"] = macd - signal

    # RSI (14 days) with Wilder's smoothing, as used by most charting tools
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    features["rsi"] = 100 - 100 / (1 + gain / loss)

    # Stochastic oscillator (14, 3)
    low_14, high_14 = low.rolling(14).min(), high.rolling(14).max()
    features["stoch_k"] = 100 * (close - low_14) / (high_14 - low_14)
    features["stoch_d"] = features["stoch_k"].rolling(3).mean()

    # Bollinger bands (20, 2): where the price sits inside the bands, and their width
    ma_20, std_20 = close.rolling(20).mean(), close.rolling(20).std()
    features["bb_position"] = (close - ma_20) / (2 * std_20)
    features["bb_width"] = 4 * std_20 / ma_20

    # Volatility: average true range (14 days, Wilder's smoothing) as a fraction of the price
    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    features["atr"] = true_range.ewm(alpha=1 / 14, adjust=False).mean() / close

    # Commodity Channel Index (20)
    typical_price = (high + low + close) / 3
    mean_deviation = typical_price.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    features["cci"] = (typical_price - typical_price.rolling(20).mean()) / (0.015 * mean_deviation)

    # Shape of the day's candle
    features["day_range"] = (high - low) / close
    features["close_vs_open"] = close / df["open"] - 1

    # Volume compared with its recent average
    features["volume_vs_ma20"] = volume / volume.rolling(20).mean()
    features["volume_change"] = volume.pct_change()

    # Momentum: log returns over the last N days
    log_close = np.log(close)
    for days in [1, 2, 3, 5, 7, 10, 14, 20]:
        features[f"return_{days}d"] = log_close - log_close.shift(days)

    return features.replace([np.inf, -np.inf], np.nan)


def next_day_return(close: pd.Series) -> pd.Series:
    """The prediction target: log return from today's close to tomorrow's close."""
    return np.log(close.shift(-1) / close).rename("next_return")


def make_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Features X, target y (next-day log return) and today's close, without NaN rows."""
    X = add_features(df)
    data = X.join(next_day_return(df["close"])).join(df["close"]).dropna()
    return data[X.columns], data["next_return"], data["close"]
