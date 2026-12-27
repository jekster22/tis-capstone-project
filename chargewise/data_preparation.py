"""Step 2b - Data preparation: cleaning, hourly aggregation and the daily KPI.

KPI definition (identical for training, forecasting and verification):

    smart-charging spread (EUR/MWh) =
        mean hourly day-ahead price 18:00-22:00 (hours starting 18, 19, 20, 21)
      - mean of the 4 cheapest hourly prices of the same calendar day

Days and hours are in Europe/Vienna local time. Since 1 Oct 2025 prices are
published per 15 minutes; they are first averaged to hourly prices.
Because the 4 cheapest hours are by definition at most as expensive as any
other 4 hours, the KPI is always >= 0.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config
from .config import Paths

log = logging.getLogger(__name__)


def clean_prices(prices: pd.Series) -> tuple[pd.Series, dict]:
    """Basic quality checks. Negative and very high prices are real market
    outcomes, so they are kept; only impossible values are removed."""
    s = prices.astype("float64")
    report = {"n_raw_values": int(s.size)}
    report["n_duplicates_removed"] = int(s.index.duplicated().sum())
    s = s[~s.index.duplicated(keep="last")].sort_index()
    bad = ~np.isfinite(s)
    report["n_non_finite_removed"] = int(bad.sum())
    s = s[~bad]
    report["n_negative_prices"] = int((s < 0).sum())
    report["min_price"] = float(s.min())
    report["max_price"] = float(s.max())
    return s, report


def to_hourly(prices: pd.Series) -> pd.Series:
    """Average any resolution (60 or 15 min) to hourly prices, local time index.

    Resampling is done in UTC: Vienna's offset is a whole number of hours, so UTC
    hour bins are exactly local hour bins and DST switches are handled correctly.
    """
    utc = prices.tz_convert("UTC")
    hourly = utc.resample("1h").mean().dropna()
    hourly.index = hourly.index.tz_convert(config.TIMEZONE)
    hourly.index.name = "timestamp_local"
    hourly.name = "price_eur_mwh"
    return hourly


def compute_daily_kpi(hourly: pd.Series) -> pd.DataFrame:
    """Compute the smart-charging spread for every local calendar day.

    Returns a DataFrame indexed by date (daily frequency, naive) with the KPI
    and its components. Days with missing hours get NaN as KPI.
    """
    if hourly.index.tz is None:
        raise ValueError("hourly prices need a timezone-aware index")
    local = hourly.tz_convert(config.TIMEZONE)
    df = pd.DataFrame(
        {
            "price": local.to_numpy(),
            "date": local.index.tz_localize(None).normalize(),
            "hour": local.index.hour,
        }
    )
    grouped = df.groupby("date")
    n_hours = grouped["price"].size()
    daily_mean = grouped["price"].mean()

    evening = df[df["hour"].isin(config.EVENING_HOURS)].groupby("date")["price"].agg(["mean", "size"])

    df["rank"] = grouped["price"].rank(method="first")
    cheapest = df[df["rank"] <= config.N_CHEAPEST_HOURS].groupby("date")["price"].mean()

    out = pd.DataFrame(
        {
            "n_hours": n_hours,
            "daily_mean_price": daily_mean,
            "evening_price": evening["mean"],
            "n_evening_hours": evening["size"],
            "cheapest4_price": cheapest,
        }
    )
    out["n_evening_hours"] = out["n_evening_hours"].fillna(0).astype(int)
    valid = (out["n_hours"] >= config.MIN_HOURS_PER_DAY) & (out["n_evening_hours"] == len(config.EVENING_HOURS))
    out[config.KPI_NAME] = np.where(valid, out["evening_price"] - out["cheapest4_price"], np.nan)
    out["savings_eur_per_charge"] = out[config.KPI_NAME] / 1000.0 * config.KWH_PER_CHARGE
    out["is_valid"] = valid

    full_index = pd.date_range(out.index.min(), out.index.max(), freq="D", name="date")
    out = out.reindex(full_index)
    out["is_valid"] = out["is_valid"].fillna(False).astype(bool)
    return out


def kpi_series_for_modelling(daily: pd.DataFrame, cutoff: pd.Timestamp | None = None) -> pd.Series:
    """Gap-free daily KPI series used by the models.

    Single missing days (rare data gaps) are filled by linear interpolation;
    the series ends at the last valid day (or at ``cutoff``).
    """
    y = daily[config.KPI_NAME].astype("float64")
    if cutoff is not None:
        y = y[y.index <= cutoff]
    last_valid = y.last_valid_index()
    first_valid = y.first_valid_index()
    if last_valid is None:
        raise ValueError("No valid KPI values available.")
    y = y.loc[first_valid:last_valid].interpolate(limit=7, limit_direction="both")
    y = y.ffill()
    y = y.clip(lower=0.0)
    y = y.asfreq("D")
    y.name = config.KPI_NAME
    return y


def prepare(paths: Paths, prices: pd.Series) -> tuple[pd.Series, pd.DataFrame, dict]:
    clean, report = clean_prices(prices)
    hourly = to_hourly(clean)
    daily = compute_daily_kpi(hourly)

    report["first_day"] = str(daily.index.min().date())
    report["last_day"] = str(daily.index.max().date())
    report["n_days"] = int(len(daily))
    report["n_valid_days"] = int(daily["is_valid"].sum())
    report["n_invalid_days"] = int((~daily["is_valid"]).sum())
    report["n_hourly_values"] = int(hourly.size)

    hourly.to_frame().to_parquet(paths.hourly_prices)
    daily.to_parquet(paths.daily_kpi)
    log.info(
        "Prepared %s days (%s -> %s), %s valid KPI days",
        report["n_days"], report["first_day"], report["last_day"], report["n_valid_days"],
    )
    return hourly, daily, report


def load_daily_kpi(paths: Paths) -> pd.DataFrame:
    if not paths.daily_kpi.exists():
        raise FileNotFoundError(f"{paths.daily_kpi} not found - run the 'prepare' step first.")
    daily = pd.read_parquet(paths.daily_kpi)
    daily.index = pd.DatetimeIndex(daily.index, name="date")
    return daily


def load_hourly(paths: Paths) -> pd.Series:
    hourly = pd.read_parquet(paths.hourly_prices)["price_eur_mwh"]
    return hourly.tz_convert(config.TIMEZONE) if hourly.index.tz is not None else hourly
