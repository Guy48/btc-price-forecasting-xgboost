import pandas as pd
import pytest

from download_data import COLUMNS, clean, plan_downloads, to_seconds


@pytest.mark.parametrize("raw", [1_700_000_000, 1_700_000_000_000, 1_700_000_000_000_000])
def test_timestamps_in_s_ms_and_us_are_converted_to_seconds(raw):
    assert to_seconds(pd.Series([raw])).iloc[0] == 1_700_000_000


def test_clean_drops_header_rows_and_sorts():
    raw = pd.DataFrame([COLUMNS,
                        [1735689600000000, 1, 2, 0.5, 1.5, 10, 1735775999999999, 5, 3, 1, 2, 0],
                        [1704067200000, 1, 2, 0.5, 1.5, 10, 1704153599999, 5, 3, 1, 2, 0]], columns=COLUMNS)
    assert clean(raw)["open_time"].tolist() == [1704067200, 1735689600]


def test_plan_uses_monthly_files_for_complete_months_and_daily_files_at_the_edges():
    plan = plan_downloads("2024-01-30", "2024-03-02")
    assert plan == [("daily", "2024-01-30"), ("daily", "2024-01-31"), ("monthly", "2024-02"),
                    ("daily", "2024-03-01"), ("daily", "2024-03-02")]


def test_plan_for_exact_months_and_single_days():
    assert plan_downloads("2024-02-01", "2024-03-31") == [("monthly", "2024-02"), ("monthly", "2024-03")]
    assert plan_downloads("2024-05-17", "2024-05-17") == [("daily", "2024-05-17")]
