import pandas as pd
import pytest

from backtest import COST, backtest

HALF_COST = 1 - COST / 2  # what is left after paying one side of the trading cost


def make_days(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    """Daily (open, low, close) rows."""
    return pd.DataFrame(rows, columns=["open", "low", "close"], index=pd.date_range("2024-01-01", periods=len(rows)))


def test_no_buy_signal_means_no_trades():
    days = make_days([(100, 99, 100)] * 5)
    zeros = pd.Series(0.0, index=days.index)
    equity, trades, days_in_market = backtest(days, zeros, zeros + 0.01)
    assert trades == [] and days_in_market == 0 and (equity == 1.0).all()


def test_stop_loss_sells_at_the_stop_price_and_pays_fees():
    days = make_days([(100, 99, 100), (100, 97, 99), (99, 98, 99)])
    predicted = pd.Series([0.02, -0.01, -0.01], index=days.index)  # buy on day 0 (2% >= 0.75%)
    stop = pd.Series(0.02, index=days.index)                          # stop 2% below entry: 98
    equity, trades, days_in_market = backtest(days, predicted, stop)
    assert trades == [pytest.approx(HALF_COST * 0.98 * HALF_COST - 1)]  # day 1 low 97 hits the stop at 98
    assert days_in_market == 1


def test_stop_loss_fills_at_the_open_when_the_day_opens_below_it():
    days = make_days([(100, 99, 100), (95, 94, 96)])
    predicted = pd.Series([0.02, -0.01], index=days.index)
    equity, trades, _ = backtest(days, predicted, pd.Series(0.02, index=days.index))
    assert trades == [pytest.approx(HALF_COST * 0.95 * HALF_COST - 1)]


def test_sells_at_the_close_when_the_prediction_turns_negative():
    days = make_days([(100, 99, 100), (100, 99.5, 110), (110, 109, 111)])
    predicted = pd.Series([0.02, -0.01, 0.0], index=days.index)
    equity, trades, _ = backtest(days, predicted, pd.Series(0.02, index=days.index))
    assert trades == [pytest.approx(HALF_COST * 1.10 * HALF_COST - 1)]
    assert equity.iloc[-1] == pytest.approx(HALF_COST * 1.10 * HALF_COST)
