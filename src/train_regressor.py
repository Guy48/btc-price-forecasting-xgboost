"""
Bitcoin next-day prediction with XGBoost, Random Forest and an LSTM.

Pipeline:
    load daily candles -> build features -> chronological train/test split
    -> score features and keep the most important ones -> train models
    -> evaluate against the naive forecast (with significance tests)
    -> save charts, a SHAP explanation and the test-period predictions

The models predict tomorrow's log return rather than the price itself.
The predicted price is today's close * exp(predicted return), so the models
are not limited to price levels they saw during training.

The last 20% of the training period is a validation part, used only to pick
the number of XGBoost trees and LSTM epochs (early stopping). Feature scoring
uses the part before it, and after early stopping every model is retrained on
the whole training period.

Run from the repository root:
    python src/train_regressor.py
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from evaluation import NAIVE, compare_models
from features import DAILY_DATA, load_candles, make_dataset

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42
VAL_FRACTION = 0.2  # last part of the training period, used for early stopping only
XGB_PARAMS = dict(max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  objective="reg:squarederror", random_state=SEED)


def score_features(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Score every feature with 3 methods (|correlation|, Random Forest, XGBoost), each scaled to 0-1, and average."""
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1).fit(X, y)
    xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=7, random_state=SEED).fit(X, y)
    scores = pd.DataFrame({
        "correlation": X.corrwith(y).abs(),
        "random_forest": rf.feature_importances_,
        "xgboost": xgb_model.feature_importances_,
    }, index=X.columns)
    return (scores / scores.max()).mean(axis=1).sort_values(ascending=False)


def select_features(scores: pd.Series, percentile: float = 75) -> list[str]:
    """Keep the features whose score is above the given percentile (default: top 25%)."""
    return list(scores[scores >= np.percentile(scores, percentile)].index)


def fit_xgboost(X: pd.DataFrame, y: pd.Series) -> xgb.XGBRegressor:
    """Pick the number of trees by early stopping on the last 20% of the data, then retrain on all of it."""
    n_val = int(len(X) * VAL_FRACTION)
    finder = xgb.XGBRegressor(n_estimators=500, early_stopping_rounds=50, **XGB_PARAMS)
    finder.fit(X.iloc[:-n_val], y.iloc[:-n_val], eval_set=[(X.iloc[-n_val:], y.iloc[-n_val:])], verbose=False)
    return xgb.XGBRegressor(n_estimators=finder.best_iteration + 1, **XGB_PARAMS).fit(X, y)


def fit_random_forest(X: pd.DataFrame, y: pd.Series) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_split=5, min_samples_leaf=2,
                                 random_state=SEED, n_jobs=-1).fit(X, y)


def make_sequences(X: np.ndarray, seq_length: int) -> np.ndarray:
    """Sliding windows for the LSTM: window i holds rows i-seq_length+1 .. i."""
    return np.stack([X[i - seq_length + 1:i + 1] for i in range(seq_length - 1, len(X))])


def lstm_predict(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame,
                 seq_length: int = 10) -> tuple[np.ndarray, int] | None:
    """Train an LSTM on the last `seq_length` days of features and predict the test rows.

    Early stopping on the last 20% of the training windows picks the number of
    epochs; a fresh model is then trained on all windows for that many epochs.
    Returns (predictions, epochs), or None if TensorFlow is not installed.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # hide TensorFlow's internal log messages
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # oneDNN speedups can change results between CPUs
    try:
        import tensorflow as tf
    except ImportError:
        return None
    tf.get_logger().setLevel("ERROR")  # e.g. harmless "retracing" warnings when called once per fold
    tf.config.experimental.enable_op_determinism()
    n = seq_length

    # Neural networks need scaled inputs; fit the scalers on training data only
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train.to_frame())
    windows = make_sequences(x_scaler.transform(X_train), n)
    targets = y_scaler.transform(y_train.to_frame()).ravel()[n - 1:]
    # Test windows start with the last n-1 training days, so every test day gets a prediction
    test_windows = make_sequences(x_scaler.transform(pd.concat([X_train.iloc[-(n - 1):], X_test])), n)

    def build_model():
        tf.keras.utils.set_random_seed(SEED)
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(n, X_train.shape[1])),
            tf.keras.layers.LSTM(64, return_sequences=True),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
        return model

    # validation_split takes the last 20% of the (time-ordered) windows
    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10)
    history = build_model().fit(windows, targets, epochs=100, batch_size=32, validation_split=VAL_FRACTION,
                                shuffle=False, callbacks=[early_stop], verbose=0)
    epochs = int(np.argmin(history.history["val_loss"])) + 1

    model = build_model()
    model.fit(windows, targets, epochs=epochs, batch_size=32, shuffle=False, verbose=0)
    predicted = y_scaler.inverse_transform(model.predict(test_windows, verbose=0)).ravel()
    return predicted, epochs


class BitcoinPricePredictor:
    def __init__(self, csv_path: Path = DAILY_DATA, test_size: float = 0.2, seq_length: int = 10):
        self.csv_path = csv_path
        self.test_size = test_size
        self.seq_length = seq_length
        self.models = {}
        self.predictions = {}  # model name -> predicted next-day log return for each test day

    def load_data(self):
        candles = load_candles(self.csv_path)
        print(f"Loaded {len(candles)} days: {candles.index[0].date()} to {candles.index[-1].date()}")
        self.X, self.y, self.close = make_dataset(candles)
        print(f"Built {self.X.shape[1]} features for {len(self.X)} days "
              "(the first ~200 days are used up by the 200-day moving average)")

    def split_data(self):
        """Chronological split: the model never trains on days after the test period starts."""
        split = int(len(self.X) * (1 - self.test_size))
        self.X_train, self.X_test = self.X.iloc[:split], self.X.iloc[split:]
        self.y_train, self.y_test = self.y.iloc[:split], self.y.iloc[split:]
        self.close_test = self.close.iloc[split:]
        print(f"Train: {len(self.X_train)} days ({self.X_train.index[0].date()} to {self.X_train.index[-1].date()})")
        print(f"Test:  {len(self.X_test)} days ({self.X_test.index[0].date()} to {self.X_test.index[-1].date()})")

    def calculate_feature_importance(self):
        """Score features on the training period without its validation part (kept for early stopping)."""
        print("\nScoring features (correlation, Random Forest, XGBoost)...")
        n_fit = len(self.X_train) - int(len(self.X_train) * VAL_FRACTION)
        self.importance = score_features(self.X_train.iloc[:n_fit], self.y_train.iloc[:n_fit])

    def select_important_features(self, percentile: float = 75):
        self.selected = select_features(self.importance, percentile)
        print(f"Selected {len(self.selected)} of {len(self.importance)} features: {', '.join(self.selected)}")

    def train_xgboost(self):
        model = fit_xgboost(self.X_train[self.selected], self.y_train)
        print(f"XGBoost: early stopping chose {model.n_estimators} trees, retrained on the full training period")
        self.models["XGBoost"] = model
        self.predictions["XGBoost"] = pd.Series(model.predict(self.X_test[self.selected]), index=self.y_test.index)

    def train_random_forest(self):
        model = fit_random_forest(self.X_train[self.selected], self.y_train)
        print("Random Forest: trained")
        self.models["RandomForest"] = model
        self.predictions["RandomForest"] = pd.Series(model.predict(self.X_test[self.selected]), index=self.y_test.index)

    def train_lstm(self):
        result = lstm_predict(self.X_train[self.selected], self.y_train, self.X_test[self.selected], self.seq_length)
        if result is None:
            print("LSTM: TensorFlow is not installed, skipping")
            return
        predicted, epochs = result
        print(f"LSTM: early stopping chose {epochs} epochs, retrained on the full training period")
        self.predictions["LSTM"] = pd.Series(predicted, index=self.y_test.index)

    def train_models(self):
        print("\nTraining models...")
        self.train_xgboost()
        self.train_random_forest()
        self.train_lstm()

    def evaluate_models(self):
        """Price errors and direction accuracy against the baselines, with p-values."""
        self.results = compare_models(self.close_test, self.y_test, self.predictions)
        print("\nTest-period results (p-values: Diebold-Mariano vs naive, binomial vs coin flip)")
        print("=" * 120)
        print(self.results.round(3).to_string(na_rep="-"))
        print("=" * 120)
        self.results.round(4).to_csv(RESULTS_DIR / "regression_metrics.csv")

    def save_predictions(self):
        """Predicted returns for every test day; the input for backtest.py."""
        table = pd.DataFrame({"close": self.close_test, "actual_return": self.y_test, **self.predictions})
        table.round(6).to_csv(RESULTS_DIR / "test_predictions.csv", index_label="date")

    def plot_results(self, last_days: int = 90):
        colors = {"XGBoost": "tab:orange", "RandomForest": "tab:green", "LSTM": "tab:red"}
        recent = self.y_test.index[-last_days:]
        predicted_day = recent + pd.Timedelta(days=1)  # row t predicts the close of day t+1

        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle("Bitcoin next-day prediction - test period", fontsize=16, fontweight="bold")

        ax = axes[0, 0]
        close, actual = self.close_test[recent], self.y_test[recent]
        ax.plot(predicted_day, close * np.exp(actual), label="Actual", color="tab:blue", linewidth=2)
        ax.plot(predicted_day, close, label=NAIVE, color="gray", linewidth=4, alpha=0.4)
        ax.plot(predicted_day, close * np.exp(self.predictions["XGBoost"][recent]), label="XGBoost", color="tab:orange")
        ax.set_title(f"Price, last {last_days} test days (XGBoost almost covers the naive line)")
        ax.set_ylabel("Price ($)")
        ax.legend()

        ax = axes[0, 1]
        ax.bar(predicted_day, 100 * actual, color="lightgray", label="Actual")
        for name, predicted in self.predictions.items():
            ax.plot(predicted_day, 100 * predicted[recent], label=name, color=colors.get(name))
        ax.set_title(f"Daily return, last {last_days} test days")
        ax.set_ylabel("Return (%)")
        ax.legend()

        ax = axes[1, 0]
        mae = self.results["MAE ($)"].dropna()
        bars = ax.bar(mae.index, mae.values, color=[colors.get(m, "gray") for m in mae.index])
        ax.bar_label(bars, fmt="$%.0f")
        ax.set_title("Mean absolute error of the predicted price (lower is better)")
        ax.set_ylabel("MAE ($)")

        ax = axes[1, 1]
        direction = self.results["Direction accuracy (%)"].dropna()
        bars = ax.bar(direction.index, direction.values, color=[colors.get(m, "gray") for m in direction.index])
        ax.bar_label(bars, labels=[f"{acc:.1f}%\np={p:.2f}" for acc, p in
                                   zip(direction, self.results.loc[direction.index, "p-value (direction)"])])
        ax.axhline(50, color="black", linestyle=":", label="coin flip")
        ax.set_ylim(0, 100)
        ax.set_title("Direction accuracy: up/down predicted correctly (p = chance of luck)")
        ax.set_ylabel("Accuracy (%)")
        ax.legend()

        for ax in axes.flat:
            ax.grid(alpha=0.3)
            ax.tick_params(axis="x", labelrotation=20)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "regression_results.png", dpi=120)
        plt.close(fig)

    def plot_feature_importance(self, top: int = 20):
        scores = self.importance.head(top)[::-1]
        colors = ["tab:blue" if name in self.selected else "lightgray" for name in scores.index]
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(scores.index, scores.values, color=colors)
        ax.set_title(f"Top {top} features by importance (training data)\nblue = selected for the models")
        ax.set_xlabel("Average of correlation, Random Forest and XGBoost importance (0-1)")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "feature_importance.png", dpi=120)
        plt.close(fig)

    def plot_shap(self):
        """SHAP values: how much each feature pushed each test-day XGBoost prediction up or down.

        Uses XGBoost's built-in TreeSHAP (pred_contribs), so no extra library is needed.
        """
        X = self.X_test[self.selected]
        contributions = self.models["XGBoost"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
        order = np.argsort(np.abs(contributions).mean(axis=0))  # most important feature at the top
        rng = np.random.default_rng(SEED)
        fig, ax = plt.subplots(figsize=(9, 6))
        for row, j in enumerate(order):
            points = ax.scatter(100 * contributions[:, j], row + rng.uniform(-0.3, 0.3, len(X)),
                                c=X.iloc[:, j].rank(pct=True), cmap="coolwarm", s=8, alpha=0.7)
        ax.set_yticks(range(len(order)), [X.columns[j] for j in order])
        ax.axvline(0, color="gray", linewidth=1)
        ax.set_xlabel("SHAP value: effect on the predicted next-day return (percentage points)")
        ax.set_title("Why XGBoost predicts what it predicts (SHAP values, test period)")
        fig.colorbar(points, ax=ax, label="feature value (low = blue, high = red)", ticks=[])
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "shap_xgboost.png", dpi=120)
        plt.close(fig)

    def run_pipeline(self):
        RESULTS_DIR.mkdir(exist_ok=True)
        self.load_data()
        self.split_data()
        self.calculate_feature_importance()
        self.select_important_features()
        self.train_models()
        self.evaluate_models()
        self.save_predictions()
        self.plot_results()
        self.plot_feature_importance()
        self.plot_shap()
        print(f"\nCharts and tables saved to {RESULTS_DIR}")


if __name__ == "__main__":
    BitcoinPricePredictor().run_pipeline()
