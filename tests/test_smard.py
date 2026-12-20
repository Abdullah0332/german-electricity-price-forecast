import math

import pandas as pd
import pytest

from epf.smard import SERIES, WEEK_MS, SmardClient, chunk_url, index_url, parse_chunk, select_chunks

CHUNK_START_MS = 1733094000000  # 2024-12-02 00:00 Europe/Berlin


def test_urls_follow_the_smard_scheme():
    price = SERIES["price"]
    assert index_url(price) == "https://www.smard.de/app/chart_data/4169/DE-LU/index_hour.json"
    assert chunk_url(price, CHUNK_START_MS) == (
        "https://www.smard.de/app/chart_data/4169/DE-LU/4169_DE-LU_hour_1733094000000.json"
    )


def test_parse_chunk_reads_a_real_week(price_chunk):
    series = parse_chunk(price_chunk)
    assert len(series) == 7 * 24
    assert series.index[0] == pd.Timestamp("2024-12-01 23:00", tz="UTC")
    assert series.iloc[0] == pytest.approx(74.77)
    assert series.index.is_monotonic_increasing
    assert series.notna().all()


def test_parse_chunk_turns_null_into_nan():
    series = parse_chunk({"series": [[CHUNK_START_MS, 10.0], [CHUNK_START_MS + 3_600_000, None]]})
    assert series.iloc[0] == 10.0
    assert math.isnan(series.iloc[1])


def test_select_chunks_keeps_only_overlapping_weeks():
    weeks = [CHUNK_START_MS + i * WEEK_MS for i in range(4)]
    start = weeks[1] + 1000
    end = weeks[2]  # exclusive, so the third week is not needed
    assert select_chunks(weeks, start, end) == [weeks[1]]
    assert select_chunks(weeks, weeks[0], weeks[3] + 1) == weeks


def test_fetch_series_merges_trims_and_requests_only_needed_chunks(price_chunk):
    requested = []

    def fake_get_json(url: str) -> dict:
        requested.append(url)
        if url.endswith("index_hour.json"):
            return {"timestamps": [CHUNK_START_MS - WEEK_MS, CHUNK_START_MS]}
        if str(CHUNK_START_MS) in url:
            return price_chunk
        raise AssertionError(f"unexpected request: {url}")

    start = pd.Timestamp("2024-12-03", tz="Europe/Berlin")
    end = pd.Timestamp("2024-12-05", tz="Europe/Berlin")
    series = SmardClient(get_json=fake_get_json).fetch_series(SERIES["price"], start, end)

    assert len(requested) == 2  # the index and one chunk
    assert len(series) == 48
    assert series.index[0] == start
    assert series.index[-1] == end - pd.Timedelta(hours=1)
    assert series.name == "price"


def test_fetch_series_fails_clearly_when_nothing_is_available():
    client = SmardClient(get_json=lambda url: {"timestamps": [CHUNK_START_MS]})
    start = pd.Timestamp("2030-01-01", tz="UTC")
    with pytest.raises(ValueError, match="no 'price' data"):
        client.fetch_series(SERIES["price"], start, start + pd.Timedelta(days=1))
