"""Tests for the download code, with the web APIs replaced by fakes (no internet needed)."""

import json

import numpy as np
import pandas as pd

from chargewise import config, data_acquisition
from chargewise.config import get_paths


class FakeResponse:
    def __init__(self, payload, status_code=200, headers=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_energy_charts_parsing_and_caching(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params)
        start = pd.Timestamp(params["start"], tz=config.TIMEZONE)
        end = pd.Timestamp(params["end"], tz=config.TIMEZONE) + pd.Timedelta(days=1)
        idx = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq="15min", inclusive="left")
        prices = list(np.linspace(10, 100, len(idx)))
        prices[3] = None  # missing values must be dropped
        return FakeResponse({"unix_seconds": [int(t.timestamp()) for t in idx], "price": prices, "unit": "EUR / MWh"})

    monkeypatch.setattr(data_acquisition.requests, "get", fake_get)
    monkeypatch.setattr(data_acquisition, "ENERGY_CHARTS_PAUSE_S", 0)
    paths = get_paths(root=tmp_path)
    start = pd.Timestamp("2024-12-30", tz=config.TIMEZONE)
    end = pd.Timestamp("2025-01-03", tz=config.TIMEZONE)

    prices = data_acquisition.download_prices(paths, source="energy-charts", start=start, end=end)
    assert len(calls) == 2  # one request per calendar year
    assert prices.index.tz is not None and str(prices.index.tz) == "UTC"
    assert prices.index.is_monotonic_increasing and not prices.index.duplicated().any()
    assert prices.notna().all()
    assert paths.raw_prices.exists()
    meta = json.loads(paths.raw_metadata.read_text())
    assert meta["source"] == "energy-charts"

    # second run: completed years come from the cache, no new requests
    data_acquisition.download_prices(paths, source="energy-charts", start=start, end=end)
    assert len(calls) == 2

    # an incomplete cached year (e.g. downloaded mid-December) is fetched again
    cache = paths.raw / "cache_energy-charts" / "2025.parquet"
    pd.read_parquet(cache).iloc[:10].to_parquet(cache)
    data_acquisition.download_prices(
        paths, source="energy-charts", start=start, end=pd.Timestamp("2026-01-01", tz=config.TIMEZONE)
    )
    assert len(calls) == 3


def test_energy_charts_rate_limit_retry(tmp_path, monkeypatch):
    responses = iter(
        [
            FakeResponse({}, status_code=429, headers={"Retry-After": "0"}),
            FakeResponse({"unix_seconds": [1735686000], "price": [42.0], "unit": "EUR/MWh"}),
        ]
    )
    monkeypatch.setattr(data_acquisition.requests, "get", lambda *a, **k: next(responses))
    monkeypatch.setattr(data_acquisition.time, "sleep", lambda s: None)
    s = data_acquisition._fetch_energy_charts(
        pd.Timestamp("2025-01-01", tz=config.TIMEZONE), pd.Timestamp("2025-01-02", tz=config.TIMEZONE)
    )
    assert s.iloc[0] == 42.0


def test_auto_source_without_key_uses_energy_charts(monkeypatch):
    monkeypatch.setattr(data_acquisition, "load_api_key", lambda: None)
    assert data_acquisition.resolve_source("auto") == "energy-charts"
    monkeypatch.setattr(data_acquisition, "load_api_key", lambda: "abc")
    assert data_acquisition.resolve_source("auto") == "entsoe"


def test_entsoe_path_with_fake_client(tmp_path, monkeypatch):
    import entsoe

    class FakeClient:
        def __init__(self, api_key, timeout=None):
            assert api_key == "token"

        def query_day_ahead_prices(self, zone, start, end):
            assert zone == "AT"
            idx = pd.date_range(start, end, freq="1h", inclusive="left")
            return pd.Series(50.0, index=idx)

    monkeypatch.setattr(entsoe, "EntsoePandasClient", FakeClient)
    monkeypatch.setattr(data_acquisition, "load_api_key", lambda: "token")
    paths = get_paths(root=tmp_path)
    prices = data_acquisition.download_prices(
        paths, source="entsoe",
        start=pd.Timestamp("2025-06-01", tz=config.TIMEZONE), end=pd.Timestamp("2025-06-03", tz=config.TIMEZONE),
    )
    assert len(prices) == 48 and (prices == 50.0).all()
