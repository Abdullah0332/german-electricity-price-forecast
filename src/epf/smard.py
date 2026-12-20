"""Client for the public SMARD chart_data endpoints, which serve a series as weekly JSON files."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import pandas as pd
import requests

BASE_URL = "https://www.smard.de/app/chart_data"
USER_AGENT = "german-electricity-price-forecast/0.1"
WEEK_MS = 7 * 24 * 3600 * 1000

JsonFetcher = Callable[[str], dict]


@dataclass(frozen=True)
class Series:
    name: str
    filter_id: int
    region: str


# Filter ids come from the SMARD download centre.
SERIES: dict[str, Series] = {
    s.name: s
    for s in [
        Series("price", 4169, "DE-LU"),  # day-ahead price, EUR/MWh
        Series("wind_onshore", 4067, "DE"),  # actual generation, MWh
        Series("wind_offshore", 1225, "DE"),
        Series("solar", 4068, "DE"),
        Series("load", 410, "DE"),  # actual grid load, MWh
        Series("wind_onshore_forecast", 123, "DE"),  # TSO day-ahead forecast, MWh
        Series("wind_offshore_forecast", 3791, "DE"),
        Series("solar_forecast", 125, "DE"),
        Series("load_forecast", 411, "DE"),
    ]
}


def index_url(series: Series, resolution: str = "hour") -> str:
    return f"{BASE_URL}/{series.filter_id}/{series.region}/index_{resolution}.json"


def chunk_url(series: Series, timestamp_ms: int, resolution: str = "hour") -> str:
    return (
        f"{BASE_URL}/{series.filter_id}/{series.region}/"
        f"{series.filter_id}_{series.region}_{resolution}_{timestamp_ms}.json"
    )


def select_chunks(timestamps: list[int], start_ms: int, end_ms: int) -> list[int]:
    """Return the weekly chunk timestamps that overlap [start_ms, end_ms)."""
    return [t for t in sorted(timestamps) if t < end_ms and t + WEEK_MS > start_ms]


def parse_chunk(payload: dict) -> pd.Series:
    """Turn one chunk payload into a float series indexed by UTC timestamp; null becomes NaN."""
    rows = payload["series"]
    index = pd.to_datetime([row[0] for row in rows], unit="ms", utc=True)
    values = [float("nan") if row[1] is None else float(row[1]) for row in rows]
    return pd.Series(values, index=index, dtype="float64")


class HttpFetcher:
    """GETs JSON over one keep-alive session, retrying transient failures."""

    def __init__(self, retries: int = 5, timeout: float = 30.0):
        # Without a shared session the server starts refusing connections part way through.
        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT
        self._retries = retries
        self._timeout = timeout

    def __call__(self, url: str) -> dict:
        last_error: Exception | None = None
        for attempt in range(self._retries):
            try:
                response = self._session.get(url, timeout=self._timeout)
                if response.status_code < 500:
                    response.raise_for_status()  # a 4xx will not fix itself
                    return response.json()
                last_error = requests.HTTPError(f"{response.status_code} for {url}")
            except (requests.ConnectionError, requests.Timeout) as error:
                last_error = error
            time.sleep(2**attempt)
        raise RuntimeError(f"giving up on {url}") from last_error


class SmardClient:
    """Downloads SMARD series. The fetcher is injectable so tests stay offline."""

    def __init__(self, get_json: JsonFetcher | None = None, resolution: str = "hour"):
        self._get_json = get_json or HttpFetcher()
        self._resolution = resolution

    def fetch_series(self, series: Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        """Fetch one series for [start, end). Both bounds must be tz-aware."""
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        index = self._get_json(index_url(series, self._resolution))
        chunks = select_chunks(index["timestamps"], start_ms, end_ms)
        if not chunks:
            raise ValueError(f"SMARD has no '{series.name}' data between {start} and {end}")

        parts = [
            parse_chunk(self._get_json(chunk_url(series, t, self._resolution))) for t in chunks
        ]
        merged = pd.concat(parts)
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged = merged[(merged.index >= start) & (merged.index < end)]
        merged.name = series.name
        return merged
