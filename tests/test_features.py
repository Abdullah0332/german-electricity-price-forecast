import numpy as np
import pandas as pd
import pytest

from epf.features import (
    FEATURE_SETS,
    build_features,
    calendar_features,
    delivery_day_start,
    lag_known_before,
    to_hourly_grid,
)

CLOCKS_GO_BACK = pd.Timestamp("2024-10-27", tz="Europe/Berlin")  # a 25 hour day


def test_to_hourly_grid_fills_missing_hours_with_nan():
    index = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 03:00"], utc=True)
    grid = to_hourly_grid(pd.DataFrame({"price": [1.0, 4.0]}, index=index))
    assert len(grid) == 4
    assert grid["price"].isna().sum() == 2


def test_delivery_day_start_uses_local_midnight():
    index = pd.DatetimeIndex(["2024-07-01 21:59", "2024-07-01 22:00"], tz="UTC")
    starts = delivery_day_start(index)
    # In summer, local midnight is 22:00 UTC of the previous calendar day.
    assert starts[0] == pd.Timestamp("2024-06-30 22:00", tz="UTC")
    assert starts[1] == pd.Timestamp("2024-07-01 22:00", tz="UTC")


def test_price_lag_is_the_value_24_hours_earlier(synthetic_raw):
    features = build_features(synthetic_raw)
    moment = pd.Timestamp("2024-08-15 10:00", tz="UTC")
    earlier = moment - pd.Timedelta(hours=24)
    assert features.loc[moment, "price_lag24"] == synthetic_raw.loc[earlier, "price"]


def test_lag_is_blanked_when_it_would_read_the_delivery_day_itself(synthetic_raw):
    features = build_features(synthetic_raw)
    local = features.index.tz_convert("Europe/Berlin")
    day = features[local.normalize() == CLOCKS_GO_BACK]
    assert len(day) == 25
    # 24 hours before the last hour of a 25 hour day is the first hour of that day.
    assert np.isnan(day["price_lag24"].iloc[-1])
    assert day["price_lag24"].iloc[:-1].notna().all()
    assert day["price_lag48"].notna().all()


def test_lag_known_before_respects_the_cutoff():
    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    values = pd.Series([1.0, 2.0, 3.0, 4.0], index=index)
    cutoff = pd.DatetimeIndex([index[2]] * 4)  # only the first two hours are known
    lagged = lag_known_before(values, 1, cutoff)
    assert np.isnan(lagged.iloc[0])
    assert lagged.iloc[1] == 1.0
    assert lagged.iloc[2] == 2.0
    assert np.isnan(lagged.iloc[3])  # source is hour 2, which is not before the cutoff


def test_previous_day_stats_match_a_manual_calculation(synthetic_raw):
    features = build_features(synthetic_raw)
    local = synthetic_raw.index.tz_convert("Europe/Berlin")
    previous_day = synthetic_raw["price"][local.normalize() == "2024-08-14"]
    row = features.loc[pd.Timestamp("2024-08-15 12:00", tz="Europe/Berlin")]
    assert row["price_prev_day_mean"] == pytest.approx(previous_day.mean())
    assert row["price_prev_day_min"] == pytest.approx(previous_day.min())
    assert row["price_prev_day_max"] == pytest.approx(previous_day.max())


def test_features_do_not_use_information_from_the_delivery_day(synthetic_raw):
    """Changing prices and actuals from day D onwards must not change day D's features."""
    day_start = pd.Timestamp("2024-10-27", tz="Europe/Berlin")  # includes the clock change
    day_end = day_start + pd.Timedelta(days=1)

    tampered = synthetic_raw.copy()
    not_known_yet = ["price", "wind_onshore", "wind_offshore", "solar", "load"]
    tampered.loc[tampered.index >= day_start, not_known_yet] += 1000.0

    columns = FEATURE_SETS["lags_and_forecasts"]
    in_day = (synthetic_raw.index >= day_start) & (synthetic_raw.index < day_end)
    original = build_features(synthetic_raw).loc[in_day, columns]
    changed = build_features(tampered).loc[in_day, columns]
    pd.testing.assert_frame_equal(original, changed)


def test_calendar_features_use_local_time_and_german_holidays():
    index = pd.DatetimeIndex(
        ["2024-10-02 22:00", "2024-10-05 10:00", "2024-10-07 10:00"], tz="UTC"
    )
    calendar = calendar_features(index)
    # 22:00 UTC on 2 October is midnight on 3 October in Berlin, German Unity Day.
    assert calendar["hour"].tolist() == [0, 12, 12]
    assert calendar["is_holiday"].tolist() == [1, 0, 0]
    assert calendar["is_weekend"].tolist() == [0, 1, 0]
    assert calendar["day_of_week"].tolist() == [3, 5, 0]


def test_feature_sets_only_name_columns_that_exist(synthetic_raw):
    features = build_features(synthetic_raw)
    for columns in FEATURE_SETS.values():
        assert set(columns) <= set(features.columns)
        assert "price" not in columns
