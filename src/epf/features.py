"""Features for day-ahead price forecasting, limited to what is known at 12:00 local time on D-1."""

from __future__ import annotations

from pathlib import Path

import holidays
import pandas as pd

from epf.smard import SERIES

LOCAL_TZ = "Europe/Berlin"
TARGET = "price"

PRICE_LAGS_HOURS = (24, 48, 168)
ACTUALS_LAG_HOURS = 48

CALENDAR_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]
PRICE_FEATURES = [f"price_lag{h}" for h in PRICE_LAGS_HOURS] + [
    "price_prev_day_mean",
    "price_prev_day_min",
    "price_prev_day_max",
    "price_prev_week_mean",
]
LAGGED_ACTUALS_FEATURES = [
    f"wind_lag{ACTUALS_LAG_HOURS}",
    f"solar_lag{ACTUALS_LAG_HOURS}",
    f"load_lag{ACTUALS_LAG_HOURS}",
]
FORECAST_FEATURES = [
    "wind_forecast",
    "solar_forecast",
    "load_forecast",
    "residual_load_forecast",
]

FEATURE_SETS: dict[str, list[str]] = {
    "lags": CALENDAR_FEATURES + PRICE_FEATURES + LAGGED_ACTUALS_FEATURES,
    "lags_and_forecasts": (
        CALENDAR_FEATURES + PRICE_FEATURES + LAGGED_ACTUALS_FEATURES + FORECAST_FEATURES
    ),
}


def load_raw(raw_dir: Path) -> pd.DataFrame:
    """Read the per-series CSVs into one frame on a gap-free hourly UTC index."""
    columns = {}
    for name in SERIES:
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run `python -m epf.download` first.")
        frame = pd.read_csv(path, index_col="timestamp_utc", parse_dates=True)
        columns[name] = frame["value"]
    return to_hourly_grid(pd.DataFrame(columns))


def to_hourly_grid(frame: pd.DataFrame) -> pd.DataFrame:
    """Reindex to every hour between the first and last row, with NaN for missing hours."""
    # Lags are computed by shifting rows, which is only correct on a gap-free index.
    frame = frame.sort_index()
    full_index = pd.date_range(frame.index[0], frame.index[-1], freq="h", tz="UTC")
    return frame.reindex(full_index)


def delivery_day_start(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Local midnight that starts each row's delivery day, as UTC timestamps."""
    return index.tz_convert(LOCAL_TZ).normalize().tz_convert("UTC")


def lag_known_before(
    values: pd.Series, hours: int, cutoff: pd.DatetimeIndex
) -> pd.Series:
    """Lag a series by `hours`, blanking rows whose source is not before `cutoff`."""
    # On the 25 hour day when clocks go back, a 24 hour lag reads the same delivery day.
    source_time = values.index - pd.Timedelta(hours=hours)
    return values.shift(hours).where(source_time < cutoff)


def previous_day_price_stats(price: pd.Series) -> pd.DataFrame:
    """Mean, min and max of the previous local day's prices, and a 7 day mean."""
    local_day = price.index.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    daily = price.groupby(local_day).agg(["mean", "min", "max"])
    daily["week_mean"] = daily["mean"].rolling(7, min_periods=7).mean()

    previous = daily.reindex(local_day - pd.Timedelta(days=1))
    previous.index = price.index
    return previous.rename(
        columns={
            "mean": "price_prev_day_mean",
            "min": "price_prev_day_min",
            "max": "price_prev_day_max",
            "week_mean": "price_prev_week_mean",
        }
    )


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(LOCAL_TZ)
    # Nationwide public holidays only. Regional holidays are ignored.
    german_holidays = holidays.Germany(years=sorted(set(local.year)))
    local_dates = pd.Series(local.date, index=index)
    return pd.DataFrame(
        {
            "hour": local.hour,
            "day_of_week": local.day_of_week,
            "month": local.month,
            "is_weekend": (local.day_of_week >= 5).astype(int),
            "is_holiday": local_dates.map(lambda day: int(day in german_holidays)),
        },
        index=index,
    )


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the model frame from `raw`, which must be on a gap-free hourly UTC index."""
    index = raw.index
    day_start = delivery_day_start(index)
    # Actual generation must be published before the auction closes at noon on D-1.
    auction_close = day_start - pd.Timedelta(hours=12)

    features = calendar_features(index)
    features[TARGET] = raw["price"]

    for hours in PRICE_LAGS_HOURS:
        features[f"price_lag{hours}"] = lag_known_before(raw["price"], hours, day_start)
    features = features.join(previous_day_price_stats(raw["price"]))

    wind = raw["wind_onshore"] + raw["wind_offshore"]
    lag = ACTUALS_LAG_HOURS
    features[f"wind_lag{lag}"] = lag_known_before(wind, lag, auction_close)
    features[f"solar_lag{lag}"] = lag_known_before(raw["solar"], lag, auction_close)
    features[f"load_lag{lag}"] = lag_known_before(raw["load"], lag, auction_close)

    features["wind_forecast"] = raw["wind_onshore_forecast"] + raw["wind_offshore_forecast"]
    features["solar_forecast"] = raw["solar_forecast"]
    features["load_forecast"] = raw["load_forecast"]
    features["residual_load_forecast"] = (
        features["load_forecast"] - features["wind_forecast"] - features["solar_forecast"]
    )

    features["delivery_date"] = index.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    return features
