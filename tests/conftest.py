"""Shared test data. `synthetic_raw` is made up and is never used for a reported result."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from epf.smard import SERIES

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def price_chunk() -> dict:
    """One real weekly SMARD price file (DE-LU, week starting 2024-12-02)."""
    return json.loads((FIXTURES / "price_chunk_1733094000000.json").read_text())


@pytest.fixture
def synthetic_raw() -> pd.DataFrame:
    """150 days of synthetic hourly data covering the clock change on 2024-10-27."""
    index = pd.date_range("2024-07-01", periods=150 * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    hour = index.hour.to_numpy()

    load = 50_000 + 10_000 * np.sin((hour - 6) / 24 * 2 * np.pi) + rng.normal(0, 500, len(index))
    solar = np.clip(20_000 * np.sin((hour - 5) / 14 * np.pi), 0, None)
    # Wind changes slowly from day to day, which is what the baselines cannot see.
    wind = 15_000 + 10_000 * np.sin(np.arange(len(index)) / 90) + rng.normal(0, 500, len(index))
    price = (load - wind - solar) / 500 + rng.normal(0, 2, len(index))

    frame = pd.DataFrame(
        {
            "price": price,
            "wind_onshore": wind * 0.8,
            "wind_offshore": wind * 0.2,
            "solar": solar,
            "load": load,
            "wind_onshore_forecast": wind * 0.8,
            "wind_offshore_forecast": wind * 0.2,
            "solar_forecast": solar,
            "load_forecast": load,
        },
        index=index,
    )
    assert set(frame.columns) == set(SERIES)
    return frame
