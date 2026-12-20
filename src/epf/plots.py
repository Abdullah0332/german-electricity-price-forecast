"""Static charts for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no display needed
import matplotlib.pyplot as plt
import pandas as pd

from epf.features import LOCAL_TZ

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"

MODEL_COLOURS = {
    "naive_weekly": "#257de0",
    "naive_daily": "#f47230",
    "gbm_lags": "#00b894",
    "gbm_lags_and_forecasts": "#6a4ce2",
}


def _style(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=MUTED, length=0)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_mae_per_fold(per_fold: pd.DataFrame, fold_labels: list[str], path: Path) -> None:
    """MAE of each model in each test block, in time order."""
    figure, axis = plt.subplots(figsize=(9, 4.5))
    positions = range(len(per_fold))
    for model, colour in MODEL_COLOURS.items():
        axis.plot(
            positions, per_fold[model], color=colour, linewidth=2, marker="o", markersize=6,
            label=model,
        )
    axis.set_xticks(list(positions), fold_labels)
    axis.set_ylim(bottom=0)
    axis.set_ylabel("MAE (EUR/MWh)", color=MUTED)
    axis.set_xlabel("Test block (first delivery day)", color=MUTED)
    axis.set_title("MAE per cross-validation fold", color=TEXT, loc="left")
    axis.legend(frameon=False, labelcolor=TEXT, ncols=2, loc="upper left")
    _style(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_forecast_week(predictions: pd.DataFrame, path: Path, days: int = 7) -> None:
    """Actual price against two forecasts for the last `days` days of the test data."""
    window = predictions.iloc[-days * 24 :]
    local_time = window.index.tz_convert(LOCAL_TZ).tz_localize(None)

    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(local_time, window["actual"], color=TEXT, linewidth=2, label="actual")
    for model in ("naive_weekly", "gbm_lags_and_forecasts"):
        axis.plot(local_time, window[model], color=MODEL_COLOURS[model], linewidth=2, label=model)
    axis.set_ylabel("Day-ahead price (EUR/MWh)", color=MUTED)
    axis.set_xlabel("Delivery time (Europe/Berlin)", color=MUTED)
    axis.set_title(f"Last {days} days of the final fold", color=TEXT, loc="left")
    axis.legend(frameon=False, labelcolor=TEXT, ncols=3, loc="upper left")
    _style(axis)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
