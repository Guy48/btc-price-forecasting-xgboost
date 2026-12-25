import numpy as np
import pandas as pd
import pytest

from evaluation import ALWAYS_UP, NAIVE, compare_models, diebold_mariano, direction_pvalue


def test_coin_flip_accuracy_is_not_significant():
    assert direction_pvalue(50, 100) > 0.4


def test_strong_accuracy_is_significant():
    assert direction_pvalue(70, 100) < 0.001


def test_diebold_mariano_detects_a_clearly_better_forecast():
    naive_errors = np.random.default_rng(0).normal(0, 2, 500)
    statistic, p_value = diebold_mariano(naive_errors * 0.5, naive_errors)
    assert statistic < 0 and p_value < 0.001


def test_diebold_mariano_for_identical_forecasts():
    errors = np.random.default_rng(1).normal(0, 1, 100)
    assert diebold_mariano(errors, errors) == (0.0, 1.0)


def test_compare_models_scores_a_perfect_model_and_the_baselines():
    close = pd.Series([100.0, 102.0, 101.0, 103.0])
    actual = pd.Series([0.02, -0.01, 0.02, -0.03])
    results = compare_models(close, actual, {"perfect": actual})
    assert results.loc["perfect", "MAE ($)"] == pytest.approx(0)
    assert results.loc["perfect", "Direction accuracy (%)"] == 100
    assert results.loc[NAIVE, "MAE vs naive (%)"] == 0
    assert results.loc[ALWAYS_UP, "Direction accuracy (%)"] == 50
