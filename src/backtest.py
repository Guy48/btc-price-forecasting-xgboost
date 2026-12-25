"""
Backtest a simple fee-aware trading strategy on the test-period predictions
written by train_regressor.py, and compare it with buy-and-hold.

Rules (daily candles, see the README for the full strategy design):
- Costs: T = 0.25% per round trip (0.1% fee on each side + ~0.05% spread),
  charged half when buying and half when selling.
- Buy, with the whole portfolio, at today's close when the predicted return
  for tomorrow is at least X = A + T, where A = 0.5% is the minimum expected
  profit worth the risk.
- While holding: keep the position if the new prediction is at least Y = 0,
  otherwise sell at the close.
- Stop-loss: if a later day's low touches the stop, sell at the stop (or at the
  open if the day opens below it). Two stop rules are compared:
    original    entry price minus half of the expected rise (the strategy design)
    volatility  entry price minus k x ATR (the average daily range). k is chosen
                on the walk-forward predictions BEFORE the test period
                (2021 - Oct 2024), then used unchanged on the test period.
- Shuffle test: every strategy is re-run 300 times with its predictions in a
  random order (same signals, random timing). The share of those runs that did
  at least as well says how likely the result is without any predictive skill.

Run from the repository root, after train_regressor.py and walk_forward.py:
    python src/backtest.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import add_features, load_candles

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
COST = 0.0025                        # T: round-trip trading cost
MIN_PROFIT = 0.005                   # A: extra expected profit needed to take the risk
BUY_THRESHOLD = MIN_PROFIT + COST    # X: minimum predicted return to buy
HOLD_THRESHOLD = 0.0                 # Y: minimum predicted return to keep holding
STOP_FRACTION = 0.5                  # original rule: stop at entry price - 50% of the expected rise
K_CHOICES = [0.5, 1.0, 1.5, 2.0, 3.0]  # volatility rule: stop at entry price - k x ATR
DEFAULT_K = 1.5                      # used if no walk-forward predictions are available
N_SHUFFLES = 300
SEED = 42


def backtest(days: pd.DataFrame, predicted: pd.Series, stop_distance: pd.Series) -> tuple[pd.Series, list[float], int]:
    """Simulate the rules day by day.

    days: open, low and close per day; predicted: predicted log return for the next day;
    stop_distance: how far below the entry price the stop is placed (0.01 = 1%) when buying on that day.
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
        if coins and day["low"] <= stop:           # stop-loss hit during the day
            sell(min(stop, day["open"]))
        prediction = predicted[date]
        if coins and prediction < HOLD_THRESHOLD:
            sell(day["close"])
        elif not coins and prediction >= BUY_THRESHOLD:
            entry_value = cash
            cash, coins = 0.0, cash * (1 - COST / 2) / day["close"]
            stop = day["close"] * (1 - stop_distance[date])
        days_in_market += coins > 0
        equity.append(cash + coins * day["close"])

    if coins:                                      # close any open position at the end
        sell(days["close"].iloc[-1])
        equity[-1] = cash
    return pd.Series(equity, index=days.index), trades, days_in_market


def summarize(equity: pd.Series, trades: list[float], days_in_market: int) -> dict:
    return {
        "Total return (%)": 100 * (equity.iloc[-1] - 1),
        "Trades": len(trades),
        "Win rate (%)": 100 * np.mean(np.array(trades) > 0) if trades else np.nan,
        "Stop distance": "",
        "Days in market (%)": 100 * days_in_market / len(equity),
    }


def shuffle_pvalue(days: pd.DataFrame, predicted: pd.Series, stop_rule, actual_return: float) -> float:
    """Share of runs with randomly re-ordered predictions that returned at least as much.

    stop_rule(predictions) -> stop distance per day. Shuffling keeps how often and how
    strongly the model signals, but removes the timing - the part that needs skill.
    """
    rng = np.random.default_rng(SEED)
    results = []
    for _ in range(N_SHUFFLES):
        shuffled = pd.Series(rng.permutation(predicted.to_numpy()), index=predicted.index)
        results.append(backtest(days, shuffled, stop_rule(shuffled))[0].iloc[-1] - 1)
    return float(np.mean(np.array(results) >= actual_return - 1e-12))


def choose_k(candles: pd.DataFrame, atr: pd.Series, test_start: pd.Timestamp, models: list[str]) -> pd.DataFrame | None:
    """Total return of each k on the walk-forward predictions before the test period (one row per model)."""
    path = RESULTS_DIR / "walk_forward_predictions.csv"
    if not path.exists():
        return None
    wf = pd.read_csv(path, index_col="date", parse_dates=True)
    wf = wf[wf.index < test_start]
    days = candles.loc[wf.index]
    rows = {}
    for name in models:
        if name in wf.columns:
            rows[name] = {k: 100 * (backtest(days, wf[name], k * atr[wf.index])[0].iloc[-1] - 1) for k in K_CHOICES}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model") if rows else None


def main():
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv", index_col="date", parse_dates=True)
    candles = load_candles()
    atr = add_features(candles)["atr"]  # average true range as a fraction of the price
    days = candles.loc[predictions.index, ["open", "low", "close"]]
    models = [col for col in predictions.columns if col not in ("close", "actual_return")]

    tuning = choose_k(candles, atr, days.index[0], models)
    if tuning is None:
        print(f"No walk-forward predictions found (run walk_forward.py first); using k = {DEFAULT_K}")
        best_k = {name: DEFAULT_K for name in models}
    else:
        print(f"Choosing k on the walk-forward predictions before {days.index[0].date()} (total return, %):")
        print(tuning.round(1).to_string())
        tuning.round(2).to_csv(RESULTS_DIR / "backtest_k_tuning.csv")
        best_k = {name: tuning.loc[name].idxmax() if name in tuning.index else DEFAULT_K for name in models}
        print("Chosen k:", ", ".join(f"{name} {k}" for name, k in best_k.items()), "\n")

    # Buy-and-hold: buy at the first close, sell at the last close, paying the same costs
    buy_and_hold = days["close"] / days["close"].iloc[0] * (1 - COST / 2)
    buy_and_hold.iloc[-1] *= 1 - COST / 2
    curves = {"original": {"Buy and hold": buy_and_hold}, "volatility": {"Buy and hold": buy_and_hold}}
    summary = {"Buy and hold": {"Total return (%)": 100 * (buy_and_hold.iloc[-1] - 1), "Trades": 1,
                                "Win rate (%)": np.nan, "Stop distance": "-", "Days in market (%)": 100.0}}

    print(f"Running each strategy with {N_SHUFFLES} shuffled versions of its predictions...")
    for name in models:
        k = best_k[name]
        rules = {
            "original": (lambda p: STOP_FRACTION * np.expm1(p), "50% of expected rise"),
            "volatility": (lambda p, k=k: pd.Series(k * atr[days.index].to_numpy(), index=p.index), f"{k:g} x ATR"),
        }
        for rule, (stop_rule, label) in rules.items():
            equity, trades, days_in_market = backtest(days, predictions[name], stop_rule(predictions[name]))
            curves[rule][name] = equity
            summary[f"{name}, {rule} stop"] = {
                **summarize(equity, trades, days_in_market),
                "Stop distance": label,
                "Shuffle test p": shuffle_pvalue(days, predictions[name], stop_rule, equity.iloc[-1] - 1),
            }

    table = pd.DataFrame.from_dict(summary, orient="index")
    print(f"Backtest {days.index[0].date()} to {days.index[-1].date()} ({len(days)} days)")
    print(f"Buy when predicted return >= {100 * BUY_THRESHOLD:.2f}%, round-trip cost {100 * COST:.2f}%")
    print("=" * 100)
    print(table.to_string(na_rep="-", formatters={"Shuffle test p": lambda v: "-" if pd.isna(v) else f"{v:.2f}"},
                          float_format=lambda v: f"{v:.1f}"))
    print("=" * 100)
    table.to_csv(RESULTS_DIR / "backtest_summary.csv", float_format="%.2f")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    titles = {"original": "Original stop: entry - 50% of the expected rise",
              "volatility": "Volatility stop: entry - k x ATR (k chosen before the test period)"}
    for ax, (rule, rule_curves) in zip(axes, curves.items()):
        for name, curve in rule_curves.items():
            ax.plot(curve.index, 100 * curve, label=name, linewidth=2 if name == "Buy and hold" else 1.5)
        ax.axhline(100, color="black", linestyle=":", linewidth=1)
        ax.set_title(titles[rule])
        ax.legend()
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", labelrotation=20)
    axes[0].set_ylabel("Portfolio value ($, start = 100, fees included)")
    fig.suptitle("Trading strategy backtest on the test period", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "backtest.png", dpi=120)
    plt.close(fig)
    print(f"Equity chart saved to {RESULTS_DIR / 'backtest.png'}")


if __name__ == "__main__":
    main()
