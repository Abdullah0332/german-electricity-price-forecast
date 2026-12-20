# german-electricity-price-forecast

Forecasts hourly day-ahead electricity prices for the Germany-Luxembourg (DE-LU) bidding zone from public [SMARD](https://www.smard.de) data, the electricity market portal of the Bundesnetzagentur, and measures how much a gradient boosting model improves on two naive baselines.

The day-ahead auction closes at 12:00 and sets the price for each hour of the next day. The project exists to get two things right that are easy to get wrong in a forecasting project: keeping information from after the auction out of the features, and evaluating on time-ordered splits.

## How it works

Four models are compared. The two GBM variants differ only in the generation forecasts, so the results show what those add on top of lags.

| Model | What it predicts |
| --- | --- |
| `naive_weekly` | The price 168 hours earlier (the same local hour one week before, except in the week after a clock change) |
| `naive_daily` | The price of the same hour on the previous day |
| `gbm_lags` | Gradient boosting on calendar features, lagged prices and lagged actual wind, solar and load |
| `gbm_lags_and_forecasts` | The same, plus the TSO day-ahead forecasts of wind, solar and load for the delivery hour |

```
smard.de chart_data (JSON, one file per series and week)
        |
        v
epf.download     9 hourly series -> data/raw/<series>.csv
        |
        v
epf.features     hourly UTC grid, calendar, price lags,
        |        lagged actuals, day-ahead generation forecasts
        v
epf.evaluate     expanding-window folds over delivery days,
        |        baselines + HistGradientBoostingRegressor per fold
        v
epf.run          reports/metrics.json, cv_results.md, two PNG charts
```

### Data

`epf.smard` is a small client for the SMARD `chart_data` endpoints. No API key is needed. Each series is served as weekly JSON files, listed in an index file. The download uses nine hourly series: the DE-LU day-ahead price, actual wind onshore, wind offshore, solar and grid load for Germany, and the day-ahead forecasts of the same four.

SMARD data is published under CC BY 4.0. Source: Bundesnetzagentur | SMARD.de.

### Features and the information cutoff

The frame is indexed by UTC hour. The delivery day is the Europe/Berlin calendar day, because that is what the auction uses. A feature for an hour of day D may only use what is known at 12:00 on D-1:

- Price lags of 24, 48 and 168 hours, plus the mean, minimum and maximum of day D-1 and the mean of the seven days ending on D-1.
- Actual wind, solar and load with a 48 hour lag.
- Hour, weekday, month, weekend flag and a flag for nationwide German public holidays.
- TSO forecasts of wind, solar and load for the delivery hour, and the residual load forecast (load minus wind minus solar).

The 24 hour price lag has one trap. On the 25 hour day when clocks go back, 24 hours before the last hour is the first hour of the same delivery day, which has not been auctioned yet. `lag_known_before` blanks those values, and `naive_daily` falls back to the 48 hour lag for that hour. A test changes all prices and actuals from a delivery day onwards and checks that the day's features stay the same.

### Model

`HistGradientBoostingRegressor` from scikit-learn with absolute error loss, learning rate 0.05, 400 iterations, 31 leaves and at least 40 samples per leaf. These values are fixed and were not tuned. The estimator accepts NaN features, so nothing is imputed.

### Evaluation

Expanding-window cross-validation over whole delivery days: six consecutive test blocks of 56 days at the end of the data. Each fold trains on every day before its test block and predicts the block once, without retraining inside it. Every prediction is still a day-ahead forecast, because all features respect the cutoff above. All four models are scored on the same hours.

## How to run

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python -m epf.download --start 2023-01-01 --end 2026-12-01   # about 1,800 small requests, 14 MB of CSV
python -m epf.run                                            # writes reports/
```

`epf.run` accepts `--folds` and `--test-days`. `data/raw/` is git-ignored. The experiment fits 12 models (two GBM variants in six folds). One fit took between 5 and 20 seconds on a laptop, depending on machine load.

## Tests

```bash
pytest -q
```

22 tests, no network access. Local runs took between 4 and 90 seconds depending on machine load, most of it in the one test that runs cross-validation on synthetic data. The SMARD client is tested against one real weekly price file kept in `tests/fixtures/` and a stubbed HTTP function. Feature and cross-validation tests use synthetic data built in `tests/conftest.py`; that data is only there to exercise the code and is not behind any number in this README.

`.github/workflows/tests.yml` is set up to run the suite on Python 3.11 and 3.13. It has not run yet (see "Not run yet").

## Results

Produced on 2026-12-19 with the two commands above. Data: hourly SMARD values from 2023-01-01 to 2026-11-30 (34,320 hours per series, no missing values in that range). Test period: 2025-12-30 to 2026-11-30, 8,064 hours. Library versions: pandas 3.1.2, scikit-learn 1.10.0, numpy 2.5.5.

Errors are in EUR/MWh. The full output is in [`reports/cv_results.md`](reports/cv_results.md) and [`reports/metrics.json`](reports/metrics.json).

All test hours pooled:

| Model | MAE | RMSE | MAE relative to `naive_weekly` |
| --- | --- | --- | --- |
| `naive_weekly` | 45.00 | 68.12 | 1.00 |
| `naive_daily` | 33.51 | 51.80 | 0.74 |
| `gbm_lags` | 30.17 | 45.72 | 0.67 |
| `gbm_lags_and_forecasts` | 25.69 | 39.98 | 0.57 |

MAE per fold:

| Fold | Test block | `naive_weekly` | `naive_daily` | `gbm_lags` | `gbm_lags_and_forecasts` |
| --- | --- | --- | --- | --- | --- |
| 1 | 2025-12-30 to 2026-02-23 | 24.05 | 20.30 | 17.02 | 12.12 |
| 2 | 2026-02-24 to 2026-04-20 | 45.95 | 36.39 | 28.53 | 14.34 |
| 3 | 2026-04-21 to 2026-06-15 | 36.72 | 31.05 | 23.14 | 17.68 |
| 4 | 2026-06-16 to 2026-08-10 | 34.65 | 28.03 | 25.26 | 25.98 |
| 5 | 2026-08-11 to 2026-10-05 | 49.54 | 38.81 | 37.87 | 33.31 |
| 6 | 2026-10-06 to 2026-11-30 | 79.05 | 46.44 | 49.17 | 50.69 |

![MAE per fold](reports/mae_per_fold.png)

What the numbers show:

- Over the whole test period the GBM with generation forecasts has the lowest MAE, 43% below the weekly baseline and 23% below the daily one.
- The gain is not stable. In folds 1 to 3 the forecasts cut the MAE of the lag-only GBM by a quarter to a half. In fold 4 the two GBMs are level.
- In fold 6 the daily naive baseline beats both GBMs. A pooled MAE hides this, which is why the per-fold table is here.
- From fold 4 to fold 6 the error of every model rises, so the later test blocks were harder to predict in general.

The chart below shows the last week of fold 6. The GBM is below the actual price for most of the week.

![Last week of the final fold](reports/forecast_last_week.png)

A possible explanation, not tested: prices in autumn 2026 were above most of the training range. The mean price in fold 6 was 205 EUR/MWh, and the 90th percentile of all earlier prices was 150. A tree model predicts averages of training targets, so it has few examples to draw on at that level, while `naive_daily` copies yesterday's level. The first item under next steps is the experiment that would check this.

## Not run yet

- Hyperparameter tuning. The GBM settings are fixed defaults. Tuning needs a validation split inside each training window so the test folds stay untouched. No extra data or hardware is needed, only the code and a few minutes of CPU.
- Daily retraining. Each fold fits once and predicts 56 days. Refitting every day is closer to how a forecast would run in production and takes 336 model fits per variant. At 5 to 20 seconds per fit that is roughly half an hour to two hours per variant.
- The GitHub Actions workflow. It is written but has not run, because the repository has not been pushed. It needs a GitHub repository with Actions enabled.
- Any download window other than 2023-01-01 to 2026-12-01.

## Limitations

- Publication time of the TSO forecasts. The day-ahead forecast values are used as SMARD publishes them, and it has not been verified that each value was available before 12:00 on D-1. `gbm_lags` uses only data that is certainly available by then. Read `gbm_lags_and_forecasts` as the result under the assumption that a comparable forecast is available at auction time.
- SMARD can revise actual generation and load after first publication. The lagged actuals here are the values on the download date, not the values visible on the day.
- Hourly resolution. The auction moved to 15 minute products on 1 October 2025. In the one week checked, in November 2026, the SMARD hourly price matched the mean of the four quarter-hour prices to within rounding. The project forecasts that hourly mean, not the 15 minute prices.
- No fuel, carbon or cross-border features. Gas and CO2 prices set the price level when gas plants are marginal, and neither is on SMARD.
- Point forecasts only. No prediction intervals.
- One test year. The folds cover December 2025 to November 2026, and the fold results differ enough that another year could rank the models differently.
- Regional public holidays are ignored.

## Next steps

1. Forecast the price relative to a recent level, for example the difference to the mean of the previous seven days, and add the level back afterwards. This should let the GBM follow level shifts like the one in fold 6. It is not in this version because the idea came from looking at the test folds, so it needs a fresh evaluation period to be a fair test.
2. Tune hyperparameters with a nested time-series split.
3. Retrain daily or weekly inside each fold and measure the difference.
4. Add a linear model with the same features (the LEAR model from the price forecasting literature is the usual reference) as a stronger baseline.
5. Add quantile loss models for prediction intervals.

## License

MIT, see [LICENSE](LICENSE). The SMARD data is not part of this repository apart from one weekly sample file used in tests (CC BY 4.0, Bundesnetzagentur | SMARD.de).
