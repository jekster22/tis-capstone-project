"""Feature engineering for the direct multi-horizon models.

A forecast is made at an *origin* day t (the last day with known data) for a
target day d = t + h, h = 1 .. H. Every training row combines

* origin features   - what we know at t (recent levels of the KPI), and
* target features   - the calendar of d (weekday, holiday, season, horizon).

Prices move between very different regimes (e.g. the 2022 energy crisis), so
all KPI-based features and the target are divided by the *current level*
L_t = mean KPI of the last 28 days. The models therefore learn relative
patterns ("Mondays are 15 % above the recent level") that transfer across
regimes; forecasts are multiplied by L_t again.

Only information available at the origin is used, so there is no leakage.
"""

from __future__ import annotations

from functools import lru_cache

import holidays as _holidays
import numpy as np
import pandas as pd

from . import config

MIN_HISTORY_DAYS = 91  # an origin needs this much history for its features


@lru_cache(maxsize=None)
def austrian_holidays(first_year: int = 2015, last_year: int = 2030) -> frozenset:
    hol = _holidays.country_holidays("AT", years=range(first_year, last_year + 1))
    return frozenset(pd.Timestamp(d) for d in hol.keys())


def is_holiday(dates: pd.DatetimeIndex) -> np.ndarray:
    hol = austrian_holidays()
    return np.array([pd.Timestamp(d) in hol for d in dates.normalize()], dtype=bool)


def effective_weekday(dates: pd.DatetimeIndex) -> np.ndarray:
    """Weekday 0-6, but public holidays count as Sunday (6)."""
    dow = np.asarray(dates.day_of_week)
    return np.where(is_holiday(dates), 6, dow)


def current_level(y: pd.Series) -> float:
    """Level used for scaling: mean of the last LEVEL_WINDOW days (floored at 1)."""
    return float(max(y.iloc[-config.LEVEL_WINDOW:].mean(), 1.0))


def _origin_table(y: pd.Series) -> pd.DataFrame:
    """Features describing the history up to and including each origin day."""
    level = y.rolling(config.LEVEL_WINDOW, min_periods=config.LEVEL_WINDOW).mean().clip(lower=1.0)
    t = pd.DataFrame(index=y.index)
    t["level"] = level
    t["log_level"] = np.log(level)
    t["last_1"] = y / level
    t["mean_7"] = y.rolling(7).mean() / level
    t["mean_91"] = y.rolling(91).mean() / level
    t["std_28"] = y.rolling(28).std() / level
    t["max_28"] = y.rolling(28).max() / level
    # mean of the same (effective) weekday over the last 4 weeks, one column per weekday
    eff = effective_weekday(y.index)
    for w in range(7):
        same = y.where(eff == w)
        t[f"wd_mean_{w}"] = same.rolling(28, min_periods=1).mean() / level
    return t


ORIGIN_FEATURES = ["log_level", "last_1", "mean_7", "mean_91", "std_28", "max_28"]


def _target_table(dates: pd.DatetimeIndex) -> pd.DataFrame:
    eff = effective_weekday(dates)
    f = pd.DataFrame(index=dates)
    for w in range(7):
        f[f"dow_{w}"] = (eff == w).astype(float)
    f["is_holiday"] = is_holiday(dates).astype(float)
    doy = dates.day_of_year.to_numpy()
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    md = dates.month * 100 + dates.day
    f["holiday_season"] = ((md >= 1224) | (md <= 106)).astype(float)
    f["_eff_weekday"] = eff
    return f


def _assemble(origins: pd.DataFrame, origin_dates, target_dates: pd.DatetimeIndex) -> pd.DataFrame:
    tgt = _target_table(target_dates)
    o = origins.loc[origin_dates].reset_index(drop=True)
    X = pd.DataFrame({c: o[c].to_numpy() for c in ORIGIN_FEATURES})
    eff = tgt["_eff_weekday"].to_numpy()
    wd_cols = o[[f"wd_mean_{w}" for w in range(7)]].to_numpy()
    X["same_weekday_4w"] = wd_cols[np.arange(len(o)), eff]
    horizon = (target_dates - pd.DatetimeIndex(origin_dates)).days.to_numpy()
    X["horizon"] = horizon
    X["log_horizon"] = np.log(horizon)
    for c in tgt.columns:
        if not c.startswith("_"):
            X[c] = tgt[c].to_numpy()
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    return X


def build_training_set(y: pd.Series, max_horizon: int) -> tuple[pd.DataFrame, np.ndarray]:
    """All (origin, horizon) pairs whose target day is inside ``y``."""
    y = y.asfreq("D")
    origins = _origin_table(y)
    dates = y.index
    values = y.to_numpy()
    o_list, t_list, rows_y = [], [], []
    valid_origin = np.arange(len(y)) >= MIN_HISTORY_DAYS - 1
    for h in range(1, max_horizon + 1):
        idx = np.where(valid_origin[: len(y) - h])[0]
        if idx.size == 0:
            continue
        o_list.append(dates[idx])
        t_list.append(dates[idx + h])
        rows_y.append(values[idx + h] / origins["level"].to_numpy()[idx])
    if not o_list:
        raise ValueError("Not enough history to build a training set.")
    origin_dates = pd.DatetimeIndex(np.concatenate(o_list))
    target_dates = pd.DatetimeIndex(np.concatenate(t_list))
    X = _assemble(origins, origin_dates, target_dates)
    target = np.concatenate(rows_y)
    keep = np.isfinite(target)
    return X[keep].reset_index(drop=True), target[keep]


def build_prediction_set(y: pd.Series, target_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, float]:
    """Feature rows for forecasting ``target_dates`` from the last day of ``y``."""
    y = y.asfreq("D")
    origins = _origin_table(y)
    origin = y.index[-1]
    if (target_dates <= origin).any():
        raise ValueError("Target dates must lie after the last observed day.")
    X = _assemble(origins, [origin] * len(target_dates), target_dates)
    return X, current_level(y)
