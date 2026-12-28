"""Tests for the cleaning rules, the outlier rule and the time split. Run:  python -m pytest"""
import pandas as pd
import pytest

from common import is_outlier, load
from validate import time_folds


@pytest.fixture
def cleaned(tmp_path):
    """Four small loads, saved and read back through load()."""
    raw = pd.DataFrame({"date": ["2025-01-01"] * 3 + ["2025-01-02"], "distance": [100, 300, 700, 1500],
                        "weight": [-20000, 30000, None, 40000], "market_index": [1.0, 1.2, None, 5.0],
                        "quote_signal": [2.0] * 4, "posted_rate": [250, 600, 1400, 3000]})
    path = tmp_path / "loads.csv"
    raw.to_csv(path, index=False)
    return load(path)


def test_negative_weight_becomes_positive(cleaned):
    assert cleaned["weight"].iloc[0] == 20000


def test_missing_market_index_takes_the_same_days_median(cleaned):
    assert cleaned["market_index"].iloc[2] == pytest.approx(1.1)   # not affected by the 5.0 next day


def test_quote_signal_is_dropped(cleaned):
    assert "quote_signal" not in cleaned


def test_rate_per_mile(cleaned):
    assert cleaned["rpm"].tolist() == pytest.approx([2.5, 2.0, 2.0, 2.0])


def loads_with(rpm):
    return pd.DataFrame({"equipment": "Dry Van", "band": 1, "rpm": rpm})


def test_outlier_rule_is_under_half_or_over_double():
    reference = loads_with([2.0, 2.0, 2.0])
    result = is_outlier(loads_with([0.99, 1.0, 2.0, 4.0, 4.01]), reference)
    assert result.tolist() == [True, False, False, False, True]


def test_outlier_medians_come_from_the_reference_only():
    # Ten test loads at $10/mile must not make $10/mile look normal.
    assert is_outlier(loads_with([10.0] * 10), loads_with([2.0] * 3)).all()


def test_training_always_ends_before_testing_starts():
    days = pd.DataFrame({"date": pd.date_range("2025-01-01", "2025-10-31")})
    folds = list(time_folds(days))
    assert len(folds) == 3
    for _, train, test in folds:
        assert train["date"].max() < test["date"].min()
