"""
Evaluation shared by the scripts: price errors, direction accuracy and
significance tests that say whether a result could just be luck.

- Direction accuracy is tested against a coin flip with a one-sided binomial
  test: "how likely is at least this many correct calls if every call were a
  50/50 guess?"
- Price errors are compared with the naive forecast using the Diebold-Mariano
  test (absolute-error loss, one-day horizon, with the Harvey-Leybourne-Newbold
  small-sample correction): "is the difference in errors bigger than chance?"
"""
import numpy as np
import pandas as pd
from scipy import stats

NAIVE = "Naive (tomorrow = today)"
ALWAYS_UP = "Always up"


def direction_pvalue(correct: int, total: int) -> float:
    """One-sided binomial test: probability of >= `correct` hits out of `total` by guessing."""
    return stats.binomtest(correct, total, p=0.5, alternative="greater").pvalue


def diebold_mariano(errors_a: np.ndarray, errors_b: np.ndarray) -> tuple[float, float]:
    """Diebold-Mariano test of equal accuracy for two series of forecast errors.

    Returns (statistic, two-sided p-value). A negative statistic means
    forecast A has the smaller absolute errors.
    """
    d = np.abs(np.asarray(errors_a, float)) - np.abs(np.asarray(errors_b, float))
    n = len(d)
    if np.allclose(d, 0):
        return 0.0, 1.0
    statistic = d.mean() / np.sqrt(d.var(ddof=1) / n) * np.sqrt((n - 1) / n)
    return statistic, 2 * stats.t.sf(abs(statistic), df=n - 1)


def compare_models(close: pd.Series, actual_return: pd.Series, predicted_returns: dict) -> pd.DataFrame:
    """Compare each model's predicted next-day log returns with the naive and "always up" baselines.

    close: today's close for each day; actual_return / predicted_returns: log return to tomorrow.
    """
    actual_price = close * np.exp(actual_return)
    naive_error = (actual_price - close).to_numpy()
    naive_mae = np.abs(naive_error).mean()
    n = len(actual_return)

    def price_errors(error: np.ndarray) -> dict:
        return {
            "MAE ($)": np.abs(error).mean(),
            "RMSE ($)": np.sqrt(np.mean(error ** 2)),
            "MAPE (%)": 100 * np.mean(np.abs(error) / actual_price.to_numpy()),
            "MAE vs naive (%)": 100 * (np.abs(error).mean() - naive_mae) / naive_mae,
        }

    rows = {NAIVE: price_errors(naive_error)}
    for name, predicted in predicted_returns.items():
        error = (actual_price - close * np.exp(predicted)).to_numpy()
        correct = int(np.sum(np.sign(np.asarray(predicted)) == np.sign(actual_return.to_numpy())))
        rows[name] = {
            **price_errors(error),
            "p-value (MAE vs naive)": diebold_mariano(error, naive_error)[1],
            "Direction accuracy (%)": 100 * correct / n,
            "p-value (direction)": direction_pvalue(correct, n),
        }
    up_days = int(np.sum(actual_return.to_numpy() > 0))
    rows[ALWAYS_UP] = {"Direction accuracy (%)": 100 * up_days / n, "p-value (direction)": direction_pvalue(up_days, n)}
    return pd.DataFrame(rows).T
