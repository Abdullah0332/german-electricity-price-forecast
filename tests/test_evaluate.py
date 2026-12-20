import numpy as np
import pandas as pd
import pytest

from epf.evaluate import (
    MODEL_NAMES,
    cross_validate,
    expanding_window_folds,
    mae,
    rmse,
    summarise,
    usable_rows,
)
from epf.features import build_features
from epf.models import naive_daily


def test_metrics():
    actual = pd.Series([10.0, 20.0, 30.0])
    predicted = pd.Series([12.0, 20.0, 26.0])
    assert mae(actual, predicted) == pytest.approx(2.0)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(20 / 3))


def test_folds_are_consecutive_and_end_on_the_last_day():
    first, last = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31")
    folds = expanding_window_folds(first, last, n_splits=3, test_days=28)

    assert [f.number for f in folds] == [1, 2, 3]
    assert folds[-1].test_end == last + pd.Timedelta(days=1)
    for fold in folds:
        assert (fold.test_end - fold.test_start).days == 28
    for earlier, later in zip(folds, folds[1:]):
        assert earlier.test_end == later.test_start


def test_folds_refuse_too_little_training_history():
    first, last = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-06-30")
    with pytest.raises(ValueError, match="not enough history"):
        expanding_window_folds(first, last, n_splits=3, test_days=28, min_train_days=365)


def test_naive_daily_falls_back_to_two_days_earlier():
    frame = pd.DataFrame({"price_lag24": [50.0, np.nan], "price_lag48": [40.0, 45.0]})
    assert naive_daily(frame).tolist() == [50.0, 45.0]


def test_usable_rows_drops_hours_no_baseline_can_predict(synthetic_raw):
    features = build_features(synthetic_raw)
    usable = usable_rows(features)
    assert len(usable) == len(features) - 168  # the first week has no weekly lag
    assert usable["price"].notna().all()


def test_cross_validate_on_synthetic_data(synthetic_raw):
    features = build_features(synthetic_raw)
    predictions, folds = cross_validate(features, n_splits=2, test_days=14, min_train_days=60)

    assert len(folds) == 2
    assert set(MODEL_NAMES) <= set(predictions.columns)
    assert predictions[MODEL_NAMES].notna().all().all()
    assert predictions.index.is_unique
    for fold in folds:
        days = features.loc[predictions.index[predictions["fold"] == fold.number], "delivery_date"]
        assert days.min() == fold.test_start
        assert days.max() == fold.test_end - pd.Timedelta(days=1)

    overall, per_fold = summarise(predictions)
    assert list(overall.index) == MODEL_NAMES
    assert per_fold.shape == (2, len(MODEL_NAMES))
    # The synthetic price is a function of forecast residual load.
    assert overall.loc["gbm_lags_and_forecasts", "mae"] < overall.loc["naive_weekly", "mae"]
