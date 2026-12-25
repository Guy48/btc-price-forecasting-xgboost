"""
Predict whether Bitcoin closes higher tomorrow (up/down classification) with XGBoost.

Hyperparameters are tuned with a randomized search over time-series
cross-validation folds: each fold trains on the past and validates on the
period right after it. Only the training period is used for tuning; the test
period is touched once, at the end.

Run from the repository root:
    python src/train_classifier.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBClassifier

from evaluation import direction_pvalue
from features import load_candles, make_dataset

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42
CONFIDENCE = 0.6  # a "confident" prediction: probability of "up" >= 0.6 or <= 0.4


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    X, next_return, _ = make_dataset(load_candles())
    y = (next_return > 0).astype(int)  # 1 = tomorrow closes higher, 0 = lower

    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    print(f"Train: {len(X_train)} days, test: {len(X_test)} days ({X_test.index[0].date()} to {X_test.index[-1].date()})")

    print("Tuning XGBoost with randomized search + time-series cross-validation...")
    search = RandomizedSearchCV(
        # n_jobs=1: the search already runs candidates in parallel, so each model uses one core
        XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1),
        param_distributions={
            "n_estimators": [50, 100, 200, 300, 500],
            "learning_rate": [0.01, 0.03, 0.1, 0.3],
            "max_depth": [2, 3, 4, 5, 7],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.5, 0.8, 1.0],
        },
        n_iter=30,
        scoring="accuracy",
        cv=TimeSeriesSplit(n_splits=4),
        random_state=SEED,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)
    print(f"Cross-validation accuracy (training period): {100 * search.best_score_:.1f}%")

    model = search.best_estimator_  # refit on the whole training period
    prob_up = model.predict_proba(X_test)[:, 1]
    y_pred = (prob_up >= 0.5).astype(int)

    # Baseline: always predict the class that was most common in the training period
    majority = int(y_train.mean() >= 0.5)
    confident = (prob_up >= CONFIDENCE) | (prob_up <= 1 - CONFIDENCE)
    metrics = {
        "XGBoost accuracy (%)": 100 * accuracy_score(y_test, y_pred),
        "p-value vs coin flip": direction_pvalue(int((y_test == y_pred).sum()), len(y_test)),
        f"Always '{'up' if majority else 'down'}' accuracy (%)": 100 * np.mean(y_test == majority),
        "Confident days": int(confident.sum()),
        "Accuracy on confident days (%)": 100 * accuracy_score(y_test[confident], y_pred[confident]) if confident.any() else np.nan,
    }

    print("\nTest-period results")
    print("=" * 50)
    for name, value in metrics.items():
        print(f"{name:35s} {value:.3g}" if isinstance(value, float) else f"{name:35s} {value}")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=["down", "up"], zero_division=0))
    pd.Series(metrics).round(3).to_csv(RESULTS_DIR / "classification_metrics.csv", header=["value"])

    fig, ax = plt.subplots(figsize=(5, 4.5))
    display = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["down", "up"], cmap="Blues",
                                                      ax=ax, colorbar=False, im_kw={"vmin": 0})
    for text in display.text_.ravel():
        text.set_color("white")
    ax.set_title(f"Up/down classifier - test period\naccuracy {metrics['XGBoost accuracy (%)']:.1f}%")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)
    print(f"Confusion matrix saved to {RESULTS_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
