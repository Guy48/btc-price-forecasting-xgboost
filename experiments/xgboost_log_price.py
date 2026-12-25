"""
Early experiments, kept to document what did NOT work: XGBoost predicting the
next candle's log price directly.

Presets (one per experiment from the project's history):
    minute_first_try     2 months of 1-minute candles, 6 simple features
    minute_full_history  all 1-minute candles, 40 moving-window features
    daily                daily candles Aug 2025 - Apr 2026, moving averages + RSI

What goes wrong: the target is a price level. Tree models can only predict
values they saw during training, so when the test period's prices are outside
the training range the predictions go flat. The final models in src/ predict
returns instead.

Run from the repository root:
    python experiments/xgboost_log_price.py --preset daily
The 1-minute presets need data/BTCUSDT_1m.csv (see the README).
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, RESULTS_DIR = ROOT / "data", ROOT / "results"

PRESETS = {
    "minute_first_try": {
        "file": "BTCUSDT_1m.csv", "start": "2025-12-01", "end": "2026-02-01", "features": "simple",
    },
    "minute_full_history": {
        "file": "BTCUSDT_1m.csv", "start": None, "end": None,
        "features": [f"sma_{w}" for w in range(1, 50, 5)] + [f"ema_{w}" for w in range(1, 200, 20)]
                    + [f"vol_{w}" for w in range(1, 20, 2)] + [f"num_trade_{w}" for w in range(1, 20, 2)],
    },
    "daily": {
        "file": "BTCUSDT_1d.csv", "start": "2025-08-17", "end": "2026-04-01",
        "features": [f"sma_{w}" for w in range(1, 50)] + [f"rsi_{w}" for w in range(1, 5)],
    },
}


def load_data(file: str, start: str | None, end: str | None) -> pd.DataFrame:
    path = DATA_DIR / file
    if not path.exists():
        dates = "--start 2017-08-17 --end 2026-02-12 --interval 1m" if "_1m" in file else \
                "--start 2018-04-01 --end 2026-04-01 --interval 1d"
        raise SystemExit(f"{path} not found. Download it first:\n  python src/download_data.py {dates}")
    df = pd.read_csv(path, usecols=["open_time", "close", "volume", "num_trades"],
                     dtype={"volume": "float32", "num_trades": "float32"})
    df.index = pd.to_datetime(df.pop("open_time"), unit="s")
    if start:
        df = df[df.index >= start]
    if end:
        df = df[df.index < pd.Timestamp(end) + pd.Timedelta(days=1)]  # end date is inclusive
    return df


def simple_features(df: pd.DataFrame) -> pd.DataFrame:
    """The first feature set: current price, two recent returns, two moving averages, last volume."""
    log_close = np.log(df["close"])
    return pd.DataFrame({
        "close_t": df["close"],
        "ret_1": log_close - log_close.shift(1),
        "ret_2": log_close.shift(1) - log_close.shift(2),
        "sma_5": df["close"].rolling(5, min_periods=1).mean().shift(1),
        "sma_60": df["close"].rolling(60, min_periods=1).mean().shift(1),
        "vol_1": df["volume"].shift(1),
    })


def window_features(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Features described by name: sma_W, ema_W, rsi_W, vol_W, ret_W or num_trade_W (W = window).

    Rolling features are shifted by one candle, so the value at time t uses data up to t-1.
    Stored as float32 to keep millions of 1-minute rows in memory.
    """
    close, log_close = df["close"], np.log(df["close"])
    delta = close.diff()
    features = {}
    for name in names:
        match = re.fullmatch(r"(sma|ema|rsi|vol|ret|num_trade)_(\d+)", name)
        if not match:
            raise ValueError(f"Unknown feature name: {name}")
        kind, w = match.group(1), int(match.group(2))
        if kind == "sma":
            features[name] = close.rolling(w, min_periods=1).mean().shift(1)
        elif kind == "ema":
            features[name] = close.ewm(span=w, adjust=False).mean().shift(1)
        elif kind == "rsi":
            gain = delta.clip(lower=0).rolling(w, min_periods=1).mean().shift(1)
            loss = (-delta).clip(lower=0).rolling(w, min_periods=1).mean().shift(1)
            features[name] = (100 - 100 / (1 + gain / loss)).where(loss > 0, 100.0)
        elif kind == "vol":
            features[name] = df["volume"].rolling(w, min_periods=1).mean().shift(1)
        elif kind == "ret":
            features[name] = log_close - log_close.shift(w)
        elif kind == "num_trade":
            features[name] = df["num_trades"].rolling(w, min_periods=1).sum().shift(1)
    features["close_t"] = close
    features["log_close"] = log_close
    return pd.DataFrame({name: values.astype("float32") for name, values in features.items()})


def evaluate(X: pd.DataFrame, y: pd.Series, current_log_price: pd.Series, preset: str) -> None:
    """Chronological 80/20 split, train XGBoost, print metrics and save a chart."""
    split = int(len(X) * 0.8)
    X_train, X_test, y_train, y_test = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
    current_log = current_log_price.iloc[split:].to_numpy(float)
    print(f"Train: {len(X_train):,} candles, test: {len(X_test):,} candles "
          f"({X_test.index[0]} to {X_test.index[-1]})")

    model = XGBRegressor(n_estimators=70, random_state=42, verbosity=0)
    model.fit(X_train, y_train)
    predicted_log = model.predict(X_test)

    actual_price, predicted_price = np.exp(y_test.to_numpy(float)), np.exp(predicted_log.astype(float))
    current_price = np.exp(current_log)
    true_move = np.sign(y_test.to_numpy(float) - current_log)
    predicted_move = np.sign(predicted_log - current_log)
    moved = true_move != 0  # skip candles where the price did not change at all

    print(f"Log-price RMSE:       {np.sqrt(mean_squared_error(y_test, predicted_log)):.4e}")
    print(f"Price RMSE:           ${np.sqrt(mean_squared_error(actual_price, predicted_price)):,.2f}")
    print(f"Price MAE:            ${mean_absolute_error(actual_price, predicted_price):,.2f}")
    print(f"Price MAPE:           {100 * np.mean(np.abs(actual_price - predicted_price) / actual_price):.3f}%")
    print(f"Naive MAPE (next = current): {100 * np.mean(np.abs(actual_price - current_price) / actual_price):.3f}%")
    print(f"Direction accuracy:   {100 * np.mean(true_move[moved] == predicted_move[moved]):.2f}% "
          f"({moved.sum():,} candles with a price change)")
    print(f"Training price range: ${np.exp(y_train.min()):,.0f} - ${np.exp(y_train.max()):,.0f}")

    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
    step = max(1, len(X_test) // 5000)  # plot at most ~5000 points
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].plot(X_test.index[::step], actual_price[::step], label="Actual", linewidth=1.5)
    axes[0].plot(X_test.index[::step], predicted_price[::step], label="XGBoost (log-price target)", linewidth=1.2)
    axes[0].set_title(f"Experiment '{preset}': actual vs predicted price, test period")
    axes[0].set_ylabel("Price ($)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].tick_params(axis="x", labelrotation=20)
    axes[1].barh(importance.index[::-1], importance.values[::-1])
    axes[1].set_title("XGBoost feature importance (top 15)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"experiment_{preset}.png", dpi=110)
    plt.close(fig)
    print(f"Chart saved to {RESULTS_DIR / f'experiment_{preset}.png'}")


def main():
    parser = argparse.ArgumentParser(description="Re-run the early log-price XGBoost experiments.")
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument("--start", help="override the preset's first day (YYYY-MM-DD), e.g. to save memory")
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    df = load_data(preset["file"], args.start or preset["start"], preset["end"])
    print(f"Loaded {len(df):,} candles: {df.index[0]} to {df.index[-1]}")

    X = simple_features(df) if preset["features"] == "simple" else window_features(df, preset["features"])
    log_close = np.log(df["close"])
    y = log_close.shift(-1).rename("next_log_price")  # target: next candle's log price
    data = X.join(y).join(log_close.rename("current_log_price")).dropna()

    RESULTS_DIR.mkdir(exist_ok=True)
    evaluate(data[X.columns], data["next_log_price"], data["current_log_price"], args.preset)


if __name__ == "__main__":
    main()
