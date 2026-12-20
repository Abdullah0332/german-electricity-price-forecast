"""Forecast models: two naive seasonal baselines and gradient boosting."""

from __future__ import annotations

from typing import Callable

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from epf.features import FEATURE_SETS, TARGET

Baseline = Callable[[pd.DataFrame], pd.Series]


def naive_weekly(features: pd.DataFrame) -> pd.Series:
    """Seasonal naive: the price of the same hour one week earlier."""
    return features["price_lag168"]


def naive_daily(features: pd.DataFrame) -> pd.Series:
    """Same hour on the previous day, or two days earlier when the 24 hour lag is blanked."""
    return features["price_lag24"].fillna(features["price_lag48"])


BASELINES: dict[str, Baseline] = {
    "naive_weekly": naive_weekly,
    "naive_daily": naive_daily,
}


def make_gbm(random_state: int = 0) -> HistGradientBoostingRegressor:
    """Histogram gradient boosting with fixed, untuned hyperparameters."""
    return HistGradientBoostingRegressor(
        loss="absolute_error",  # the models are compared on MAE
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        random_state=random_state,
    )


def fit_predict_gbm(
    train: pd.DataFrame, test: pd.DataFrame, feature_set: str, random_state: int = 0
) -> pd.Series:
    columns = FEATURE_SETS[feature_set]
    model = make_gbm(random_state)
    model.fit(train[columns], train[TARGET])
    return pd.Series(model.predict(test[columns]), index=test.index)
