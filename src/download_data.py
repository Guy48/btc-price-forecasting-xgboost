"""
Download historical candles (klines) from Binance's free public data site
(https://data.binance.vision) and save them as one CSV file.

Binance publishes one zip file per symbol, interval and day, and one per
month. This script uses a monthly file for every month fully inside the
requested range and daily files for the partial months at the edges (about
100 downloads instead of 3,000 for 8 years). If a monthly file is not
published yet (e.g. the current month), it falls back to the daily files.
Each CSV is read in memory, timestamps are converted to seconds and
everything is joined together.

Example:
    python src/download_data.py --start 2018-04-01 --end 2026-04-01 --interval 1d
"""
import argparse
import io
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE_URL = "https://data.binance.vision/data/spot"

# Binance kline CSVs have no header row; these are the column names.
COLUMNS = ["open_time", "open", "high", "low", "close", "volume",
           "close_time", "quote_asset_volume", "num_trades",
           "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"]
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume", "quote_asset_volume",
                   "num_trades", "taker_buy_base_volume", "taker_buy_quote_volume"]


def get_requests_session(retries: int = 3, backoff_factor: float = 0.3) -> requests.Session:
    """A requests session that retries on rate limits and server errors."""
    session = requests.Session()
    retry = Retry(total=retries, backoff_factor=backoff_factor,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset(["GET"]))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def daterange(start: str, end: str) -> list[str]:
    """All dates from start to end (inclusive) as 'YYYY-MM-DD' strings."""
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    return [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]


def month_days(month: str) -> list[str]:
    """All dates of a 'YYYY-MM' month."""
    first = date.fromisoformat(f"{month}-01")
    next_month = (first + timedelta(days=32)).replace(day=1)
    return daterange(first.isoformat(), (next_month - timedelta(days=1)).isoformat())


def plan_downloads(start: str, end: str) -> list[tuple[str, str]]:
    """Files to fetch for [start, end] as (frequency, period) pairs, e.g. ("monthly", "2024-02")
    for complete months and ("daily", "2024-03-01") for days of partial months."""
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    plan = []
    month = first.replace(day=1)
    while month <= last:
        days = month_days(month.strftime("%Y-%m"))
        if first.isoformat() <= days[0] and days[-1] <= last.isoformat():
            plan.append(("monthly", month.strftime("%Y-%m")))
        else:
            plan += [("daily", day) for day in days if start <= day <= end]
        month = (month + timedelta(days=32)).replace(day=1)
    return plan


def build_url(symbol: str, interval: str, period: str, frequency: str = "daily") -> str:
    return f"{BASE_URL}/{frequency}/klines/{symbol}/{interval}/{symbol}-{interval}-{period}.zip"


def download_file(session: requests.Session, symbol: str, interval: str, period: str,
                  frequency: str = "daily") -> pd.DataFrame:
    """Download one zip file (a day or a month) and return the CSV inside it as a DataFrame."""
    response = session.get(build_url(symbol, interval, period, frequency), timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_name = next(name for name in archive.namelist() if name.endswith(".csv"))
        with archive.open(csv_name) as f:
            return pd.read_csv(f, header=None, names=COLUMNS)


def to_seconds(timestamps: pd.Series) -> pd.Series:
    """Convert epoch timestamps in seconds, milliseconds or microseconds to seconds.

    Older Binance files use milliseconds and newer ones microseconds, so the
    unit is detected per value from the number's size.
    """
    values = pd.to_numeric(timestamps, errors="coerce")
    divisor = np.where(values >= 1e15, 1_000_000, np.where(values >= 1e12, 1_000, 1))
    return (values // divisor).astype("Int64")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Make columns numeric, drop bad rows (e.g. a header line), convert times to seconds."""
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = to_seconds(df["open_time"])
    df["close_time"] = to_seconds(df["close_time"])
    df = df.dropna(subset=["open_time", "close"])
    df["num_trades"] = df["num_trades"].astype("Int64")
    return df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)


def download(start: str, end: str, symbol: str = "BTCUSDT", interval: str = "1d") -> pd.DataFrame:
    """Download all candles from start to end (inclusive) and return one clean DataFrame."""
    session = get_requests_session()
    frames = []
    for frequency, period in plan_downloads(start, end):
        try:
            frames.append(download_file(session, symbol, interval, period, frequency))
            print("Downloaded", period)
        except Exception as error:  # file not published (yet), network problem, ...
            if frequency == "daily":
                print(f"Skipped {period}: {error}")
                continue
            print(f"No monthly file for {period}, trying its daily files")
            for day in month_days(period):
                try:
                    frames.append(download_file(session, symbol, interval, day))
                    print("Downloaded", day)
                except Exception as day_error:
                    print(f"Skipped {day}: {day_error}")
    if not frames:
        raise RuntimeError("No data was downloaded for the requested range.")
    return clean(pd.concat(frames, ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Binance spot candles into one CSV.")
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last day, YYYY-MM-DD (inclusive)")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1d", help="candle size, e.g. 1m, 1h, 1d")
    parser.add_argument("--out", help="output CSV (default: data/<symbol>_<interval>.csv)")
    args = parser.parse_args()

    df = download(args.start, args.end, args.symbol, args.interval)
    out = Path(args.out) if args.out else DATA_DIR / f"{args.symbol}_{args.interval}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
