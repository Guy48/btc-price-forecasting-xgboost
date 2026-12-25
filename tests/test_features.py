import numpy as np
import pandas as pd
import pytest

from download_data import to_seconds
from features import add_features, make_dataset, next_day_return


def make_candles(days: int = 300, seed: int = 0) -> pd.DataFrame:
    """Random-walk daily candles for testing."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, days)))
    open_ = close * np.exp(rng.normal(0, 0.005, days))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, days))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, days))
    volume = rng.uniform(1_000, 5_000, days)
    index = pd.date_range("2020-01-01", periods=days, freq="D")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index)


def test_features_do_not_use_future_data():
    """Features up to day k must not change when the data after day k is removed."""
    candles = make_candles()
    cut = 250
    full = add_features(candles)
    truncated = add_features(candles.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], truncated)


def test_target_is_next_day_log_return():
    close = make_candles(50)["close"]
    target = next_day_return(close)
    assert target.iloc[10] == pytest.approx(np.log(close.iloc[11] / close.iloc[10]))
    assert np.isnan(target.iloc[-1])  # no tomorrow for the last day


def test_dataset_is_aligned_and_complete():
    X, y, close = make_dataset(make_candles())
    assert not X.isna().any().any()
    assert X.index.equals(y.index) and X.index.equals(close.index)


@pytest.mark.parametrize("raw", [1_700_000_000, 1_700_000_000_000, 1_700_000_000_000_000])
def test_timestamps_in_s_ms_and_us_are_converted_to_seconds(raw):
    assert to_seconds(pd.Series([raw])).iloc[0] == 1_700_000_000
