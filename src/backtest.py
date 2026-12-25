"""
Backtest a simple fee-aware trading strategy on the test-period predictions
written by train_regressor.py, and compare it with buy-and-hold.

Rules (daily candles, see the README for the full strategy design):
- Costs: T = 0.25% per round trip (0.1% fee on each side + ~0.05% spread),
  charged half when buying and half when selling.
- Buy, with the whole portfolio, at today's close when the predicted return
  for tomorrow is at least X = A + T, where A = 0.5% is the minimum expected
  profit worth the risk.
- Stop-loss: the entry price minus half of the expected rise. If a later day's
  low touches it, sell at the stop (or at the open if the day opens below it).
- While holding: keep the position if the new prediction is at least Y = 0,
  otherwise sell at the close.

Run from the repository root, after train_regressor.py:
    python src/backtest.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import load_candles

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
COST = 0.0025                        # T: round-trip trading cost
MIN_PROFIT = 0.005                   # A: extra expected profit needed to take the risk
BUY_THRESHOLD = MIN_PROFIT + COST    # X: minimum predicted return to buy
HOLD_THRESHOLD = 0.0                 # Y: minimum predicted return to keep holding
STOP_FRACTION = 0.5                  # stop-loss at entry price - 50% of the expected rise


def backtest(days: pd.DataFrame, predicted: pd.Series) -> tuple[pd.Series, list[float], int]:
    """Simulate the rules day by day.

    Returns the portfolio value at each close (starting at 1.0), the return of
    every completed trade, and the number of days spent holding Bitcoin.
    """
    cash, coins = 1.0, 0.0
    entry_value = stop = 0.0
    equity, trades, days_in_market = [], [], 0

    def sell(price: float) -> None:
        nonlocal cash, coins
        cash, coins = coins * price * (1 - COST / 2), 0.0
        trades.append(cash / entry_value - 1)

    for date, day in days.iterrows():
        if coins and day["low"] <= stop:          # stop-loss hit during the day
            sell(min(stop, day["open"]))
        prediction = predicted[date]               # predicted log return for tomorrow
        if coins and prediction < HOLD_THRESHOLD:
            sell(day["close"])
        elif not coins and prediction >= BUY_THRESHOLD:
            entry_value = cash
            cash, coins = 0.0, cash * (1 - COST / 2) / day["close"]
            stop = day["close"] * (1 - STOP_FRACTION * np.expm1(prediction))
        days_in_market += coins > 0
        equity.append(cash + coins * day["close"])

    if coins:                                      # close any open position at the end
        sell(days["close"].iloc[-1])
        equity[-1] = cash
    return pd.Series(equity, index=days.index), trades, days_in_market


def main():
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv", index_col="date", parse_dates=True)
    days = load_candles().loc[predictions.index, ["open", "low", "close"]]
    models = [col for col in predictions.columns if col not in ("close", "actual_return")]

    # Buy-and-hold: buy at the first close, sell at the last close, paying the same costs
    buy_and_hold = days["close"] / days["close"].iloc[0] * (1 - COST / 2)
    buy_and_hold.iloc[-1] *= 1 - COST / 2
    curves = {"Buy and hold": buy_and_hold}
    summary = {"Buy and hold": {"Total return (%)": 100 * (buy_and_hold.iloc[-1] - 1),
                                "Trades": 1, "Win rate (%)": np.nan, "Days in market (%)": 100.0}}

    for name in models:
        equity, trades, days_in_market = backtest(days, predictions[name])
        curves[name] = equity
        summary[name] = {
            "Total return (%)": 100 * (equity.iloc[-1] - 1),
            "Trades": len(trades),
            "Win rate (%)": 100 * np.mean(np.array(trades) > 0) if trades else np.nan,
            "Days in market (%)": 100 * days_in_market / len(days),
        }

    table = pd.DataFrame(summary).T
    print(f"Backtest {days.index[0].date()} to {days.index[-1].date()} ({len(days)} days)")
    print(f"Buy when predicted return >= {100 * BUY_THRESHOLD:.2f}%, round-trip cost {100 * COST:.2f}%")
    print("=" * 75)
    print(table.round(1).to_string(na_rep="-"))
    print("=" * 75)
    table.round(2).to_csv(RESULTS_DIR / "backtest_summary.csv")

    fig, ax = plt.subplots(figsize=(12, 6))
    for name, curve in curves.items():
        ax.plot(curve.index, 100 * curve, label=name, linewidth=2 if name == "Buy and hold" else 1.5)
    ax.axhline(100, color="black", linestyle=":", linewidth=1)
    ax.set_title("Trading strategy backtest on the test period (start = $100, fees included)")
    ax.set_ylabel("Portfolio value ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "backtest.png", dpi=120)
    plt.close(fig)
    print(f"Equity chart saved to {RESULTS_DIR / 'backtest.png'}")


if __name__ == "__main__":
    main()
