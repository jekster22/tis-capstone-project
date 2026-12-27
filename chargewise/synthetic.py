"""Synthetic day-ahead prices for offline testing (``python main.py --demo``).

The generator mimics the main structure of real Austrian prices (price level
regimes incl. a 2022-style crisis, morning/evening peaks, cheap nights, a solar
dip at midday in summer, weekends/holidays, noise and occasional negative
prices) so the whole pipeline can be tested without internet access.

THESE ARE NOT REAL PRICES. Demo outputs are written to ``demo_output/``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def generate_synthetic_prices(
    start: pd.Timestamp = config.HISTORY_START,
    end: pd.Timestamp | None = None,
    seed: int = 7,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    if end is None:
        end = pd.Timestamp.now(tz=config.TIMEZONE).normalize() + pd.Timedelta(days=2)
    idx = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq="1h", inclusive="left")
    local = idx.tz_convert(config.TIMEZONE)
    n = len(idx)

    # --- slowly moving price level (EUR/MWh) with an energy-crisis bump ----
    days = (local.tz_localize(None).normalize() - local.tz_localize(None).normalize()[0]).days.to_numpy()
    n_days = days.max() + 1
    walk = np.cumsum(rng.normal(0, 0.03, n_days))
    walk -= np.linspace(0, walk[-1], n_days)  # no long-run drift
    day_dates = pd.date_range(local[0].tz_localize(None).normalize(), periods=n_days, freq="D")
    t = (day_dates - pd.Timestamp("2022-08-25")).days.to_numpy()
    crisis = 2.2 * np.exp(-0.5 * (t / 120.0) ** 2)  # peak in late summer 2022
    winter = 0.12 * np.cos(2 * np.pi * (day_dates.day_of_year.to_numpy() - 15) / 365.25)
    level = 55.0 * np.exp(walk + crisis + winter) + 25.0
    level_h = level[days]

    # --- intraday shape --------------------------------------------------
    hour = local.hour.to_numpy()
    doy = local.day_of_year.to_numpy()
    summer = 0.5 * (1 - np.cos(2 * np.pi * (doy - 15) / 365.25))  # 0 winter .. 1 summer
    morning = 0.18 * np.exp(-0.5 * ((hour - 8) / 1.5) ** 2)
    evening = (0.45 - 0.15 * summer) * np.exp(-0.5 * ((hour - 19) / 1.8) ** 2)
    night = -0.30 * np.exp(-0.5 * ((hour - 3) / 2.0) ** 2)
    solar = -0.55 * summer * np.exp(-0.5 * ((hour - 13) / 2.5) ** 2)
    shape = 1.0 + morning + evening + night + solar

    # --- weekends and holidays are cheaper and flatter ------------------
    import holidays as _holidays

    at_holidays = _holidays.country_holidays("AT", years=range(start.year, end.year + 1))
    dates = local.tz_localize(None).normalize()
    is_off = (local.day_of_week.to_numpy() >= 5) | np.isin(dates.date, list(at_holidays.keys()))
    shape = np.where(is_off, 0.82 + 0.6 * (shape - 1.0), shape)

    # --- daily "wind" factor: windy days are cheap, especially at night --
    wind = rng.gamma(2.0, 0.5, n_days)
    wind_h = wind[days]
    wind_effect = 1.0 - 0.12 * (wind_h - 1.0) * (1.2 - 0.4 * np.isin(hour, [18, 19, 20, 21]))

    noise = rng.normal(0, 0.06, n)
    price = level_h * shape * wind_effect * (1 + noise)
    price = price - 30.0 * (summer > 0.8) * (hour >= 11) * (hour <= 15) * (rng.random(n) < 0.15)

    hourly = pd.Series(price, index=idx, name="price_eur_mwh")

    # --- since Oct 2025 the market clears in 15-minute steps -------------
    switch = pd.Timestamp("2025-10-01", tz=config.TIMEZONE).tz_convert("UTC")
    before = hourly[hourly.index < switch]
    after = hourly[hourly.index >= switch]
    if not after.empty:
        q_idx = pd.date_range(after.index[0], after.index[-1] + pd.Timedelta(minutes=45), freq="15min")
        quarter = after.reindex(q_idx, method="ffill")
        quarter = quarter * (1 + rng.normal(0, 0.02, len(quarter)))
        hourly = pd.concat([before, quarter])
    hourly.index.name = "timestamp_utc"
    return hourly.astype("float64")
