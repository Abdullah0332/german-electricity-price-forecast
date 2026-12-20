"""Download the SMARD series used by the forecast into data/raw/<name>.csv."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from epf.smard import SERIES, Series, SmardClient

LOCAL_TZ = "Europe/Berlin"
DEFAULT_RAW_DIR = Path("data/raw")


def save_series(values: pd.Series, path: Path) -> None:
    frame = values.rename("value").to_frame()
    frame.index.name = "timestamp_utc"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)


def download_all(
    client: SmardClient,
    start: pd.Timestamp,
    end: pd.Timestamp,
    raw_dir: Path,
    max_workers: int = 2,
) -> dict[str, int]:
    """Download every series in SERIES. Returns non-null row counts by name."""

    def fetch(series: Series) -> tuple[str, int]:
        values = client.fetch_series(series, start, end)
        save_series(values, raw_dir / f"{series.name}.csv")
        return series.name, int(values.notna().sum())

    # Two threads keep the run short without hammering the server.
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return dict(pool.map(fetch, SERIES.values()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2023-01-01", help="first local day (inclusive)")
    parser.add_argument("--end", default="2026-12-01", help="last local day (exclusive)")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args()

    start = pd.Timestamp(args.start, tz=LOCAL_TZ)
    end = pd.Timestamp(args.end, tz=LOCAL_TZ)
    counts = download_all(SmardClient(), start, end, args.raw_dir)
    for name, count in counts.items():
        print(f"{name:26s} {count:6d} hourly values")
    print(f"saved to {args.raw_dir}/")


if __name__ == "__main__":
    main()
