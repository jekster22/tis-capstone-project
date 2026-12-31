"""Step 2a - Data acquisition and storage.

Downloads the Austrian day-ahead electricity price (EUR/MWh) and stores it as
Parquet in ``data/raw``. Three sources are supported:

* ``entsoe``         - ENTSO-E Transparency Platform REST API (official source,
                       needs a free API token in ``ENTSOE_API_KEY``).
* ``energy-charts``  - Energy-Charts API by Fraunhofer ISE (no key needed,
                       republishes the same day-ahead auction prices, CC BY 4.0).
* ``csv``            - a local CSV with columns ``timestamp_utc,price_eur_mwh``.

``auto`` uses ENTSO-E when a token is available and Energy-Charts otherwise.
Downloads are cached per calendar year, so only the current year is fetched
again on a re-run.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

from . import config
from .config import Paths

log = logging.getLogger(__name__)

ENERGY_CHARTS_URL = "https://api.energy-charts.info/price"
ENERGY_CHARTS_PAUSE_S = 31  # the free API allows ~2 requests per minute


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load_api_key() -> str | None:
    """Read ``ENTSOE_API_KEY`` from the environment or from a local ``.env`` file."""
    key = os.environ.get("ENTSOE_API_KEY")
    if key:
        return key.strip()
    env_file = config.PROJECT_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ENTSOE_API_KEY") and "=" in line:
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value
    return None


def _year_chunks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    """Split [start, end) into calendar-year chunks (local time)."""
    chunks = []
    for year in range(start.year, end.year + 1):
        chunk_start = max(start, pd.Timestamp(f"{year}-01-01", tz=config.TIMEZONE))
        chunk_end = min(end, pd.Timestamp(f"{year + 1}-01-01", tz=config.TIMEZONE))
        if chunk_start < chunk_end:
            chunks.append((year, chunk_start, chunk_end))
    return chunks


def _to_clean_series(values: pd.Series) -> pd.Series:
    """Common clean-up: UTC index, float values, sorted, no duplicates."""
    s = pd.Series(values, dtype="float64").dropna()
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    s.index = s.index.tz_convert("UTC")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = "timestamp_utc"
    s.name = "price_eur_mwh"
    return s


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------
def _fetch_entsoe(start: pd.Timestamp, end: pd.Timestamp, api_key: str) -> pd.Series:
    from entsoe import EntsoePandasClient  # imported lazily: only needed for this source
    from entsoe.exceptions import NoMatchingDataError

    client = EntsoePandasClient(api_key=api_key, timeout=120)
    try:
        prices = client.query_day_ahead_prices(config.BIDDING_ZONE, start=start, end=end)
    except NoMatchingDataError:
        log.warning("ENTSO-E returned no data for %s - %s", start, end)
        return pd.Series(dtype="float64")
    if isinstance(prices, pd.DataFrame):  # newer versions may return a frame
        prices = prices.iloc[:, 0]
    return _to_clean_series(prices)


def _quarter_chunks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split [start, end) into calendar quarters: a full year of 15-minute prices in one
    request can time out on the Energy-Charts server (HTTP 504)."""
    edges = [start]
    q = start.normalize().replace(day=1)
    while True:
        q = (q + pd.offsets.QuarterBegin(startingMonth=1)).normalize()
        q = pd.Timestamp(q.date(), tz=config.TIMEZONE)
        if q >= end:
            break
        edges.append(q)
    edges.append(end)
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if a < b]


def _fetch_energy_charts_chunked(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    parts = []
    for i, (a, b) in enumerate(_quarter_chunks(start, end)):
        if i > 0:
            time.sleep(ENERGY_CHARTS_PAUSE_S)  # respect the free API's rate limit
        log.info("  Energy-Charts request %s -> %s", a.date(), b.date())
        part = _fetch_energy_charts(a, b)
        if not part.empty:
            parts.append(part)
    return _to_clean_series(pd.concat(parts)) if parts else pd.Series(dtype="float64")


def _fetch_energy_charts(start: pd.Timestamp, end: pd.Timestamp, max_retries: int = 6) -> pd.Series:
    params = {
        "bzn": config.BIDDING_ZONE,
        "start": start.strftime("%Y-%m-%d"),
        "end": (end - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),  # API end date is inclusive
    }
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(ENERGY_CHARTS_URL, params=params, timeout=120)
        except requests.exceptions.RequestException as exc:  # timeouts, connection resets
            if attempt == max_retries:
                raise
            log.info("Energy-Charts request failed (%s), retrying in 40 s", type(exc).__name__)
            time.sleep(40)
            continue
        if response.status_code == 429:
            wait = int(response.headers.get("Retry-After", 60))
            log.info("Energy-Charts rate limit reached, waiting %s s (attempt %s)", wait, attempt)
            time.sleep(wait)
            continue
        if response.status_code in (500, 502, 503, 504) and attempt < max_retries:
            log.info("Energy-Charts server error %s, retrying in 40 s (attempt %s/%s)",
                     response.status_code, attempt, max_retries)
            time.sleep(40)
            continue
        if response.status_code == 404:
            log.warning("Energy-Charts has no data for %s - %s", params["start"], params["end"])
            return pd.Series(dtype="float64")
        response.raise_for_status()
        payload = response.json()
        unit = str(payload.get("unit", "EUR/MWh"))
        if "EUR" not in unit.upper().replace(" ", ""):
            raise ValueError(f"Unexpected price unit from Energy-Charts: {unit!r}")
        timestamps = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True)
        series = pd.Series(payload["price"], index=timestamps)
        series = series[(series.index >= start) & (series.index < end)]
        return _to_clean_series(series)
    raise RuntimeError("Energy-Charts API kept failing (rate limit or server errors); try again in a few minutes.")


def _read_csv(csv_path: Path) -> pd.Series:
    df = pd.read_csv(csv_path)
    if not {"timestamp_utc", "price_eur_mwh"} <= set(df.columns):
        raise ValueError("CSV must have the columns 'timestamp_utc' and 'price_eur_mwh'.")
    series = pd.Series(df["price_eur_mwh"].values, index=pd.to_datetime(df["timestamp_utc"], utc=True))
    return _to_clean_series(series)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def resolve_source(source: str) -> str:
    if source != "auto":
        return source
    if load_api_key():
        return "entsoe"
    log.info("No ENTSOE_API_KEY found - using the Energy-Charts API (same auction prices, no key needed).")
    return "energy-charts"


def download_prices(
    paths: Paths,
    source: str = "auto",
    start: pd.Timestamp = config.HISTORY_START,
    end: pd.Timestamp | None = None,
    csv_path: Path | None = None,
    use_cache: bool = True,
) -> pd.Series:
    """Download (or load cached) day-ahead prices and store them in ``data/raw``.

    Returns a Series in EUR/MWh with a UTC DatetimeIndex. The native resolution
    is kept (hourly until Sep 2025, 15-minute afterwards).
    """
    source = resolve_source(source)
    now_local = pd.Timestamp.now(tz=config.TIMEZONE)
    if end is None:
        # day-ahead prices for tomorrow are published around noon today
        end = now_local.normalize() + pd.Timedelta(days=2)

    if source == "synthetic":
        from .synthetic import generate_synthetic_prices

        prices = generate_synthetic_prices(start=start, end=end)
    elif source == "csv":
        if csv_path is None:
            raise ValueError("--csv-path is required for source 'csv'.")
        prices = _read_csv(Path(csv_path))
    elif source in {"entsoe", "energy-charts"}:
        api_key = load_api_key() if source == "entsoe" else None
        if source == "entsoe" and not api_key:
            raise RuntimeError("Source 'entsoe' needs ENTSOE_API_KEY (environment variable or .env file).")
        cache_dir = paths.raw / f"cache_{source}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        parts = []
        requested_before = False
        # Prices downloaded in an earlier run (data/raw) - lets us fetch only the missing days
        previous = None
        if use_cache and paths.raw_prices.exists():
            try:
                previous = pd.read_parquet(paths.raw_prices)["price_eur_mwh"]
            except Exception:  # pragma: no cover - a broken file is simply ignored
                previous = None
        for year, chunk_start, chunk_end in _year_chunks(start, end):
            cache_file = cache_dir / f"{year}.parquet"
            if use_cache and year < now_local.year and cache_file.exists():
                cached = pd.read_parquet(cache_file)["price_eur_mwh"]
                # only trust the cache if it covers the chunk up to its last hour
                if not cached.empty and cached.index.max() >= chunk_end.tz_convert("UTC") - pd.Timedelta(hours=2):
                    log.info("Loading cached %s prices for %s", source, year)
                    parts.append(cached)
                    continue
            if (
                source == "energy-charts" and use_cache and previous is not None and not previous.empty
                and previous.index.min() <= chunk_start.tz_convert("UTC")
                and previous.index.max() >= chunk_start.tz_convert("UTC") + pd.Timedelta(days=7)
            ):
                # Incremental update: keep what we already have, fetch only the last days.
                known = previous[(previous.index >= chunk_start.tz_convert("UTC")) & (previous.index < chunk_end.tz_convert("UTC"))]
                fetch_from = (known.index.max().tz_convert(config.TIMEZONE).normalize() - pd.Timedelta(days=2))
                fetch_from = pd.Timestamp(fetch_from.date(), tz=config.TIMEZONE)
                if fetch_from < chunk_end:
                    log.info("Updating %s prices for %s: keeping data up to %s, downloading %s -> %s",
                             source, year, known.index.max().tz_convert(config.TIMEZONE).date(),
                             fetch_from.date(), chunk_end.date())
                    if requested_before:
                        time.sleep(ENERGY_CHARTS_PAUSE_S)
                    new_part = _fetch_energy_charts_chunked(fetch_from, chunk_end)
                    requested_before = True
                    part = _to_clean_series(pd.concat([known, new_part])) if not new_part.empty else known
                else:
                    part = known
                part.to_frame().to_parquet(cache_file)
                parts.append(part)
                continue
            log.info("Downloading %s prices for %s (%s -> %s)", source, year, chunk_start.date(), chunk_end.date())
            if source == "entsoe":
                part = _fetch_entsoe(chunk_start, chunk_end, api_key)
            else:
                if requested_before:  # respect the free API's rate limit
                    time.sleep(ENERGY_CHARTS_PAUSE_S)
                part = _fetch_energy_charts_chunked(chunk_start, chunk_end)
                requested_before = True
            if not part.empty:
                part.to_frame().to_parquet(cache_file)
            parts.append(part)
        non_empty = [p for p in parts if not p.empty]
        if not non_empty:
            raise RuntimeError(f"No price data could be downloaded from {source}.")
        prices = _to_clean_series(pd.concat(non_empty))
    else:
        raise ValueError(f"Unknown source {source!r}.")

    prices = prices[prices.index >= start.tz_convert("UTC")]
    if prices.empty:
        raise RuntimeError("The downloaded price series is empty.")

    prices.to_frame().to_parquet(paths.raw_prices)
    metadata = {
        "source": source,
        "bidding_zone": config.BIDDING_ZONE,
        "unit": "EUR/MWh",
        "downloaded_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "first_timestamp_utc": prices.index.min().isoformat(),
        "last_timestamp_utc": prices.index.max().isoformat(),
        "n_values": int(prices.size),
        "attribution": {
            "entsoe": "ENTSO-E Transparency Platform, https://transparency.entsoe.eu",
            "energy-charts": "Energy-Charts.info (Fraunhofer ISE), CC BY 4.0",
            "csv": "local CSV file",
            "synthetic": "SYNTHETIC DEMO DATA - not real prices",
        }[source],
    }
    paths.raw_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log.info("Stored %s price values (%s -> %s) in %s", f"{prices.size:,}", prices.index.min(), prices.index.max(), paths.raw_prices)
    return prices


def load_raw_prices(paths: Paths) -> pd.Series:
    if not paths.raw_prices.exists():
        raise FileNotFoundError(f"{paths.raw_prices} not found - run the 'acquire' step first.")
    return pd.read_parquet(paths.raw_prices)["price_eur_mwh"]
