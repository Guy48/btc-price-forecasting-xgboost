"""
Walk-forward validation: instead of a single train/test split, retrain the
models every 6 months on all data before that point and test them on the next
6 months. This gives 11 out-of-sample test periods (2021 - 2026) instead of
one, and a pooled test set of ~1,900 days for the significance tests.

Each fold repeats the full procedure of train_regressor.py on its own
training data: feature scoring and selection, early stopping, retraining.

Run from the repository root:
    python src/walk_forward.py            # XGBoost, Random Forest and LSTM (a few minutes)
    python src/walk_forward.py --no-lstm  # faster, without the LSTM
"""
import argparse

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from evaluation import ALWAYS_UP, compare_models
from features import load_candles, make_dataset
from train_regressor import (RESULTS_DIR, VAL_FRACTION, fit_random_forest, fit_xgboost, lstm_predict,
                             score_features, select_features)

FIRST_TEST_DAY = "2021-01-01"
STEP_MONTHS = 6


def run_fold(X_train, y_train, X_test, use_lstm: bool) -> dict:
    """Train every model on one fold's training data and return its test-period predictions."""
    n_fit = len(X_train) - int(len(X_train) * VAL_FRACTION)
    selected = select_features(score_features(X_train.iloc[:n_fit], y_train.iloc[:n_fit]))
    X_train, X_test = X_train[selected], X_test[selected]
    predictions = {
        "XGBoost": fit_xgboost(X_train, y_train).predict(X_test),
        "RandomForest": fit_random_forest(X_train, y_train).predict(X_test),
    }
    if use_lstm:
        result = lstm_predict(X_train, y_train, X_test)
        if result is not None:
            predictions["LSTM"] = result[0]
    return predictions


def plot_folds(folds: pd.DataFrame, models: list[str]) -> None:
    colors = {"XGBoost": "tab:orange", "RandomForest": "tab:green", "LSTM": "tab:red"}
    labels = [str(start)[:7] for start in folds["test start"]]
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    fig.suptitle("Walk-forward validation: 6-month test periods, models retrained before each",
                 fontsize=14, fontweight="bold")
    for name in models:
        axes[0].plot(labels, folds[f"{name} direction (%)"], marker="o", label=name, color=colors.get(name))
        axes[1].plot(labels, folds[f"{name} MAE vs naive (%)"], marker="o", label=name, color=colors.get(name))
    axes[0].plot(labels, folds["Always up (%)"], linestyle="--", color="gray", label=ALWAYS_UP)
    axes[0].axhline(50, color="black", linestyle=":", linewidth=1)
    axes[0].set_ylabel("Direction accuracy (%)")
    axes[0].set_title("Up/down predicted correctly (50% = coin flip)")
    axes[1].axhline(0, color="black", linestyle=":", linewidth=1)
    axes[1].set_ylabel("MAE vs naive (%)")
    axes[1].set_title("Price error compared with 'tomorrow = today' (below 0 = better than naive)")
    axes[1].set_xlabel("Test period start")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "walk_forward.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Walk-forward validation of the regression models.")
    parser.add_argument("--no-lstm", action="store_true", help="skip the LSTM (much faster)")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    X, y, close = make_dataset(load_candles())
    fold_rows, fold_predictions = [], []
    for start in pd.date_range(FIRST_TEST_DAY, X.index[-1], freq=f"{STEP_MONTHS}MS"):
        end = start + pd.DateOffset(months=STEP_MONTHS)
        train, test = X.index < start, (X.index >= start) & (X.index < end)
        predictions = run_fold(X[train], y[train], X[test], use_lstm=not args.no_lstm)
        fold = pd.DataFrame({"close": close[test], "actual_return": y[test], **predictions})
        fold_predictions.append(fold)

        metrics = compare_models(fold["close"], fold["actual_return"], predictions)
        row = {"test start": start.date(), "test end": fold.index[-1].date(), "train days": int(train.sum()),
               "test days": len(fold)}
        for name in predictions:
            row[f"{name} MAE vs naive (%)"] = metrics.loc[name, "MAE vs naive (%)"]
            row[f"{name} direction (%)"] = metrics.loc[name, "Direction accuracy (%)"]
        row["Always up (%)"] = metrics.loc[ALWAYS_UP, "Direction accuracy (%)"]
        fold_rows.append(row)
        print(f"Fold {start.date()} to {row['test end']}: trained on {row['train days']} days, "
              + ", ".join(f"{name} {row[f'{name} direction (%)']:.1f}%" for name in predictions))

    folds = pd.DataFrame(fold_rows)
    pooled = pd.concat(fold_predictions)
    models = [col for col in pooled.columns if col not in ("close", "actual_return")]
    summary = compare_models(pooled["close"], pooled["actual_return"], {name: pooled[name] for name in models})

    print(f"\nAll {len(folds)} test periods together ({len(pooled)} days, "
          f"{pooled.index[0].date()} to {pooled.index[-1].date()})")
    print("=" * 120)
    print(summary.round(3).to_string(na_rep="-"))
    print("=" * 120)
    for name in models:
        beats = (folds[f"{name} MAE vs naive (%)"] < 0).sum()
        print(f"{name}: better than naive in {beats} of {len(folds)} periods, "
              f"direction above 50% in {(folds[f'{name} direction (%)'] > 50).sum()} of {len(folds)}")

    folds.round(3).to_csv(RESULTS_DIR / "walk_forward_folds.csv", index=False)
    summary.round(4).to_csv(RESULTS_DIR / "walk_forward_summary.csv")
    pooled.round(6).to_csv(RESULTS_DIR / "walk_forward_predictions.csv", index_label="date")
    plot_folds(folds, models)
    print(f"\nTables and chart saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
