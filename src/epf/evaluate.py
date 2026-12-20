"""Time-series cross-validation and error metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from epf.features import FEATURE_SETS, TARGET
from epf.models import BASELINES, fit_predict_gbm

GBM_MODELS = {f"gbm_{name}": name for name in FEATURE_SETS}
MODEL_NAMES = list(BASELINES) + list(GBM_MODELS)


@dataclass(frozen=True)
class Fold:
    number: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # exclusive


def expanding_window_folds(
    first_day: pd.Timestamp,
    last_day: pd.Timestamp,
    n_splits: int,
    test_days: int,
    min_train_days: int = 365,
) -> list[Fold]:
    """Split delivery days into `n_splits` consecutive test blocks at the end."""
    end = last_day + pd.Timedelta(days=1)
    first_test_start = end - pd.Timedelta(days=n_splits * test_days)
    if (first_test_start - first_day).days < min_train_days:
        raise ValueError(
            f"not enough history: {n_splits} folds of {test_days} days leave fewer than "
            f"{min_train_days} training days before the first fold"
        )
    folds = []
    for number in range(n_splits):
        test_start = first_test_start + pd.Timedelta(days=number * test_days)
        folds.append(
            Fold(
                number=number + 1,
                test_start=test_start,
                test_end=test_start + pd.Timedelta(days=test_days),
            )
        )
    return folds


def mae(actual: pd.Series, predicted: pd.Series) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: pd.Series, predicted: pd.Series) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def usable_rows(features: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with a known target and a prediction from both baselines."""
    has_baselines = pd.concat(
        [baseline(features).notna() for baseline in BASELINES.values()], axis=1
    ).all(axis=1)
    return features[features[TARGET].notna() & has_baselines]


def cross_validate(
    features: pd.DataFrame, n_splits: int = 6, test_days: int = 56, min_train_days: int = 365
) -> tuple[pd.DataFrame, list[Fold]]:
    """Run all models over expanding-window folds, one result row per test hour."""
    data = usable_rows(features)
    days = data["delivery_date"]
    folds = expanding_window_folds(
        days.min(), days.max(), n_splits, test_days, min_train_days
    )

    results = []
    for fold in folds:
        train = data[days < fold.test_start]
        test = data[(days >= fold.test_start) & (days < fold.test_end)]

        predictions = pd.DataFrame(
            {"fold": fold.number, "actual": test[TARGET]}, index=test.index
        )
        for name, baseline in BASELINES.items():
            predictions[name] = baseline(test)
        for name, feature_set in GBM_MODELS.items():
            predictions[name] = fit_predict_gbm(train, test, feature_set)
        results.append(predictions)

    return pd.concat(results), folds


def summarise(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (overall, per_fold): pooled MAE and RMSE per model, and MAE per fold."""
    overall = pd.DataFrame(
        {
            "mae": {m: mae(predictions["actual"], predictions[m]) for m in MODEL_NAMES},
            "rmse": {m: rmse(predictions["actual"], predictions[m]) for m in MODEL_NAMES},
        }
    )
    overall.index.name = "model"

    per_fold = predictions.groupby("fold").apply(
        lambda fold: pd.Series({m: mae(fold["actual"], fold[m]) for m in MODEL_NAMES}),
        include_groups=False,
    )
    return overall, per_fold
