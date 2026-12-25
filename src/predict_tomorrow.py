"""
Predict tomorrow's Bitcoin move with the XGBoost model.

Downloads the daily candles missing since the last saved day, trains the model
on all available history (same procedure as train_regressor.py) and prints the
prediction for the day after the latest complete day.

Run from the repository root:
    python src/predict_tomorrow.py               # update the data, then predict
    python src/predict_tomorrow.py --no-download # use the data already on disk
"""
import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from download_data import download
from features import DAILY_DATA, DATA_DIR, add_features, load_candles, make_dataset
from train_regressor import RESULTS_DIR, VAL_FRACTION, fit_xgboost, score_features, select_features

LATEST_DATA = DATA_DIR / "BTCUSDT_1d_latest.csv"  # updated copy, not stored in the repository


def update_candles(download_missing: bool) -> pd.DataFrame:
    """The saved daily candles, plus any complete days missing since then (saved to LATEST_DATA)."""
    path = LATEST_DATA if LATEST_DATA.exists() else DAILY_DATA
    if download_missing:
        saved = pd.read_csv(path)
        first_missing = pd.to_datetime(saved["open_time"].max(), unit="s").date() + timedelta(days=1)
        yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
        if first_missing <= yesterday:
            print(f"Downloading {first_missing} to {yesterday}...")
            try:
                new = download(first_missing.isoformat(), yesterday.isoformat())
                pd.concat([saved, new]).drop_duplicates("open_time").to_csv(LATEST_DATA, index=False)
                path = LATEST_DATA
            except RuntimeError as error:  # nothing published yet
                print(f"No new data: {error}")
    return load_candles(path)


def main():
    parser = argparse.ArgumentParser(description="Predict tomorrow's Bitcoin move with XGBoost.")
    parser.add_argument("--no-download", action="store_true", help="do not download new days")
    args = parser.parse_args()

    candles = update_candles(download_missing=not args.no_download)
    X, y, _ = make_dataset(candles)                 # days with a known next day: training data
    latest = add_features(candles).iloc[[-1]]      # the latest complete day: what we predict from
    n_fit = len(X) - int(len(X) * VAL_FRACTION)
    selected = select_features(score_features(X.iloc[:n_fit], y.iloc[:n_fit]))
    model = fit_xgboost(X[selected], y)

    predicted = float(model.predict(latest[selected])[0])
    day, close = latest.index[0], candles["close"].iloc[-1]
    print(f"\nTrained on {len(X)} days ({X.index[0].date()} to {X.index[-1].date()})")
    print(f"Latest complete day:  {day.date()}, close ${close:,.2f}")
    print(f"Prediction for {(day + pd.Timedelta(days=1)).date()}: {100 * np.expm1(predicted):+.2f}% "
          f"-> ${close * np.exp(predicted):,.2f} ({'up' if predicted > 0 else 'down'})")

    summary = RESULTS_DIR / "walk_forward_summary.csv"
    if summary.exists():
        accuracy = pd.read_csv(summary, index_col=0).loc["XGBoost", "Direction accuracy (%)"]
        print(f"\nFor context: in walk-forward validation (2021-2026) this model called the direction "
              f"right {accuracy:.1f}% of the time - treat it as a coin flip, not as trading advice.")


if __name__ == "__main__":
    main()
