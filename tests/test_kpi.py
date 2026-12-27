"""Unit tests for the KPI definition - the most important function of the project."""

import numpy as np
import pandas as pd
import pytest

from chargewise import config
from chargewise.data_preparation import compute_daily_kpi, kpi_series_for_modelling, to_hourly

KPI = config.KPI_NAME


def hourly_day(date: str, values) -> pd.Series:
    idx = pd.date_range(date, periods=len(values), freq="1h", tz=config.TIMEZONE)
    return pd.Series(np.asarray(values, dtype=float), index=idx)


def test_kpi_simple_day():
    # price = hour of day -> cheapest 4 hours = 0,1,2,3 (mean 1.5); evening 18-21 (mean 19.5)
    day = hourly_day("2026-01-14", range(24))
    out = compute_daily_kpi(day)
    row = out.loc["2026-01-14"]
    assert row["evening_price"] == pytest.approx(19.5)
    assert row["cheapest4_price"] == pytest.approx(1.5)
    assert row[KPI] == pytest.approx(18.0)
    assert row["savings_eur_per_charge"] == pytest.approx(18.0 / 1000 * config.KWH_PER_CHARGE)


def test_kpi_is_never_negative():
    rng = np.random.default_rng(0)
    s = hourly_day("2026-02-01", rng.normal(50, 40, 24 * 30))
    out = compute_daily_kpi(s)
    assert (out[KPI].dropna() >= 0).all()


def test_quarter_hour_prices_are_averaged_to_hours():
    hourly = hourly_day("2026-01-14", range(24))
    q_idx = pd.date_range("2026-01-14", periods=96, freq="15min", tz=config.TIMEZONE)
    # four quarter-hours per hour that average to the hourly value
    quarter = pd.Series(np.repeat(np.arange(24), 4) + np.tile([-1.5, -0.5, 0.5, 1.5], 24), index=q_idx)
    a = compute_daily_kpi(to_hourly(quarter))[KPI]
    b = compute_daily_kpi(to_hourly(hourly))[KPI]
    assert a.iloc[0] == pytest.approx(b.iloc[0])


@pytest.mark.parametrize("date, n_hours", [("2026-03-29", 23), ("2026-10-25", 25)])
def test_daylight_saving_days_are_valid(date, n_hours):
    start = pd.Timestamp(date, tz=config.TIMEZONE)
    end = pd.Timestamp(pd.Timestamp(date) + pd.Timedelta(days=1), tz=config.TIMEZONE)  # next local midnight
    idx = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq="1h", inclusive="left")
    assert len(idx) == n_hours
    s = pd.Series(np.arange(n_hours, dtype=float), index=idx)
    out = compute_daily_kpi(to_hourly(s))
    assert out.loc[date, "n_hours"] == n_hours
    assert bool(out.loc[date, "is_valid"])


def test_missing_evening_hour_gives_nan():
    day = hourly_day("2026-01-14", range(24)).drop(pd.Timestamp("2026-01-14 19:00", tz=config.TIMEZONE))
    out = compute_daily_kpi(day)
    assert np.isnan(out.loc["2026-01-14", KPI])
    assert not out.loc["2026-01-14", "is_valid"]


def test_modelling_series_respects_cutoff_and_fills_gaps():
    s = hourly_day("2026-12-20", list(range(24)) * 15)  # 15 days
    daily = compute_daily_kpi(s)
    daily.loc["2026-12-25", KPI] = np.nan
    y = kpi_series_for_modelling(daily, cutoff=pd.Timestamp("2026-12-31"))
    assert y.index[-1] == pd.Timestamp("2026-12-31")
    assert y.notna().all()
    assert y.index.freqstr == "D"
