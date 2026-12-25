"""
Bitcoin next-day prediction with XGBoost, Random Forest and an LSTM.

Pipeline:
    load daily candles -> build features -> chronological train/test split
    -> score features and keep the most important ones (training data only)
    -> naive baseline -> train models -> evaluate -> save charts and predictions

The models predict tomorrow's log return rather than the price itself.
The predicted price is today's close * exp(predicted return), so the models
are not limited to price levels they saw during training.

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
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from features import DAILY_DATA, load_candles, make_dataset

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42
NAIVE = "Naive (tomorrow = today)"
ALWAYS_UP = "Always up"


def make_sequences(X: np.ndarray, seq_length: int) -> np.ndarray:
    """Sliding windows for the LSTM: window i holds rows i-seq_length+1 .. i."""
    return np.stack([X[i - seq_length + 1:i + 1] for i in range(seq_length - 1, len(X))])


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
        """Score every feature with 3 methods on the training data and average the scores."""
        print("\nScoring features (correlation, Random Forest, XGBoost)...")
        X, y = self.X_train, self.y_train
        rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1).fit(X, y)
        xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=7, random_state=SEED).fit(X, y)
        scores = pd.DataFrame({
            "correlation": X.corrwith(y).abs(),
            "random_forest": rf.feature_importances_,
            "xgboost": xgb_model.feature_importances_,
        }, index=X.columns)
        scores = scores / scores.max()  # put each method on a 0-1 scale
        self.importance = scores.mean(axis=1).sort_values(ascending=False)

    def select_important_features(self, percentile: float = 75):
        """Keep the features whose score is above the given percentile (default: top 25%)."""
        threshold = np.percentile(self.importance, percentile)
        self.selected = list(self.importance[self.importance >= threshold].index)
        print(f"Selected {len(self.selected)} of {len(self.importance)} features: {', '.join(self.selected)}")

    def calculate_baseline(self):
        """Naive forecast: tomorrow's price = today's price, i.e. a predicted return of 0."""
        self.predictions[NAIVE] = pd.Series(0.0, index=self.y_test.index)

    def train_xgboost(self):
        """Gradient-boosted trees, with early stopping on the last 20% of the training period."""
        X, y = self.X_train[self.selected], self.y_train
        n_val = int(len(X) * 0.2)
        model = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            early_stopping_rounds=50,
            random_state=SEED,
        )
        model.fit(X.iloc[:-n_val], y.iloc[:-n_val], eval_set=[(X.iloc[-n_val:], y.iloc[-n_val:])], verbose=False)
        print(f"XGBoost: early stopping kept {model.best_iteration + 1} trees")
        self.models["XGBoost"] = model
        self.predictions["XGBoost"] = pd.Series(model.predict(self.X_test[self.selected]), index=self.y_test.index)

    def train_random_forest(self):
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(self.X_train[self.selected], self.y_train)
        print("Random Forest: trained")
        self.models["RandomForest"] = model
        self.predictions["RandomForest"] = pd.Series(model.predict(self.X_test[self.selected]), index=self.y_test.index)

    def train_lstm(self):
        """LSTM on the last `seq_length` days of features. Skipped if TensorFlow is not installed."""
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's startup messages
        try:
            import tensorflow as tf
        except ImportError:
            print("LSTM: TensorFlow is not installed, skipping")
            return
        tf.keras.utils.set_random_seed(SEED)
        n = self.seq_length

        # Neural networks need scaled inputs; fit the scalers on training data only
        x_scaler = StandardScaler().fit(self.X_train[self.selected])
        y_scaler = StandardScaler().fit(self.y_train.to_frame())
        X_train = x_scaler.transform(self.X_train[self.selected])
        y_train = y_scaler.transform(self.y_train.to_frame()).ravel()
        # Test windows start with the last n-1 training days, so every test day gets a prediction
        X_test = x_scaler.transform(pd.concat([self.X_train[self.selected].iloc[-(n - 1):], self.X_test[self.selected]]))

        model = tf.keras.Sequential([
            tf.keras.Input(shape=(n, len(self.selected))),
            tf.keras.layers.LSTM(64, return_sequences=True),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
        early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        # validation_split takes the last 20% of the (time-ordered) training windows
        history = model.fit(make_sequences(X_train, n), y_train[n - 1:], epochs=100, batch_size=32,
                            validation_split=0.2, shuffle=False, callbacks=[early_stop], verbose=0)
        print(f"LSTM: trained for {len(history.history['loss'])} epochs")

        predicted = y_scaler.inverse_transform(model.predict(make_sequences(X_test, n), verbose=0)).ravel()
        self.models["LSTM"] = model
        self.predictions["LSTM"] = pd.Series(predicted, index=self.y_test.index)

    def train_models(self):
        print("\nTraining models...")
        self.train_xgboost()
        self.train_random_forest()
        self.train_lstm()

    def evaluate_models(self):
        """Price errors (MAE, RMSE, MAPE) and how often the predicted direction was right."""
        actual_price = self.close_test * np.exp(self.y_test)
        naive_mae = mean_absolute_error(actual_price, self.close_test)
        rows = {}
        for name, predicted in self.predictions.items():
            predicted_price = self.close_test * np.exp(predicted)
            mae = mean_absolute_error(actual_price, predicted_price)
            rows[name] = {
                "MAE ($)": mae,
                "RMSE ($)": np.sqrt(mean_squared_error(actual_price, predicted_price)),
                "MAPE (%)": 100 * np.mean(np.abs(actual_price - predicted_price) / actual_price),
                "MAE vs naive (%)": 100 * (mae - naive_mae) / naive_mae,
                # the naive forecast predicts "no change", so it has no direction
                "Direction accuracy (%)": np.nan if name == NAIVE else 100 * np.mean(np.sign(predicted) == np.sign(self.y_test)),
            }
        rows[ALWAYS_UP] = {"Direction accuracy (%)": 100 * np.mean(self.y_test > 0)}
        self.results = pd.DataFrame(rows).T

        print("\nTest-period results")
        print("=" * 90)
        print(self.results.round(2).to_string(na_rep="-"))
        print("=" * 90)
        self.results.round(3).to_csv(RESULTS_DIR / "regression_metrics.csv")

    def save_predictions(self):
        """Predicted returns for every test day; the input for backtest.py."""
        table = pd.DataFrame({"close": self.close_test, "actual_return": self.y_test})
        for name, predicted in self.predictions.items():
            if name != NAIVE:
                table[name] = predicted
        table.round(6).to_csv(RESULTS_DIR / "test_predictions.csv", index_label="date")

    def plot_results(self, last_days: int = 90):
        models = [name for name in self.predictions if name != NAIVE]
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
        for name in models:
            ax.plot(predicted_day, 100 * self.predictions[name][recent], label=name, color=colors.get(name))
        ax.set_title(f"Daily return, last {last_days} test days")
        ax.set_ylabel("Return (%)")
        ax.legend()

        ax = axes[1, 0]
        mae = self.results["MAE ($)"].dropna()
        bars = ax.bar(mae.index, mae.values, color=["gray"] + [colors.get(m, "tab:blue") for m in mae.index[1:]])
        ax.bar_label(bars, fmt="$%.0f")
        ax.set_title("Mean absolute error of the predicted price (lower is better)")
        ax.set_ylabel("MAE ($)")

        ax = axes[1, 1]
        direction = self.results["Direction accuracy (%)"].dropna()
        bars = ax.bar(direction.index, direction.values, color=[colors.get(m, "gray") for m in direction.index])
        ax.bar_label(bars, fmt="%.1f%%")
        ax.axhline(50, color="black", linestyle=":", label="coin flip")
        ax.set_ylim(0, 100)
        ax.set_title("Direction accuracy: up/down predicted correctly")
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

    def run_pipeline(self):
        RESULTS_DIR.mkdir(exist_ok=True)
        self.load_data()
        self.split_data()
        self.calculate_feature_importance()
        self.select_important_features()
        self.calculate_baseline()
        self.train_models()
        self.evaluate_models()
        self.save_predictions()
        self.plot_results()
        self.plot_feature_importance()
        print(f"\nCharts and tables saved to {RESULTS_DIR}")


if __name__ == "__main__":
    BitcoinPricePredictor().run_pipeline()
