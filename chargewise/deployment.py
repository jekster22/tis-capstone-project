"""Step 5 - Deployment: the final January 2027 forecast.

1. Train the selected model on all data up to the cutoff (31 Dec 2026 at most).
2. Forecast every day from the day after the last observed day to 31 Jan 2027
   and keep 1-31 Jan 2027.
3. Add an 80 % prediction interval from the model's own backtest errors.
4. Write ``predictions/predictions.parquet`` (the file we submit) and
   ``predictions/predictions_detailed.csv`` (with intervals and EUR per charge).

Once the submission deadline has passed, an existing ``predictions.parquet`` is
never overwritten; re-runs write ``predictions_rerun.parquet`` instead.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .data_preparation import kpi_series_for_modelling
from .features import current_level
from .models import get_models
from .plotting import BAND, BLUE, ORANGE, apply_style, plt, save, subtitle

log = logging.getLogger(__name__)


def training_series(daily: pd.DataFrame) -> pd.Series:
    """KPI series up to the cutoff - the only data the final model may use."""
    return kpi_series_for_modelling(daily, cutoff=config.DATA_CUTOFF)


def interval_quantiles(backtest_predictions: pd.DataFrame, model: str) -> tuple[float, float]:
    """Quantiles of the level-scaled backtest errors (actual - forecast) / level."""
    bt = backtest_predictions[backtest_predictions["model"] == model].dropna(subset=["actual"])
    if bt.empty:
        return -0.5, 0.5
    rel_err = (bt["actual"] - bt["prediction"]) / bt["level_at_origin"]
    lo, hi = config.INTERVAL_QUANTILES
    return float(rel_err.quantile(lo)), float(rel_err.quantile(hi))


def validate_submission(sub: pd.DataFrame) -> None:
    expected = pd.date_range(config.FORECAST_START, config.FORECAST_END, freq="D")
    assert list(sub.columns) == ["date", "kpi", "prediction"], sub.columns
    assert len(sub) == len(expected) == 31, f"expected 31 rows, got {len(sub)}"
    assert (pd.DatetimeIndex(sub["date"]) == expected).all(), "dates must be 1-31 Jan 2027"
    assert sub["prediction"].notna().all() and np.isfinite(sub["prediction"]).all(), "missing predictions"
    assert (sub["prediction"] >= 0).all(), "the KPI cannot be negative"


def make_forecast(
    paths: Paths,
    daily: pd.DataFrame,
    model_name: str,
    backtest_predictions: pd.DataFrame | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    y = training_series(daily)
    origin = y.index[-1]
    if origin >= config.FORECAST_START:
        raise RuntimeError("Training data reaches into the forecast window - check DATA_CUTOFF.")
    model = get_models([model_name])[model_name]
    horizon_dates = pd.date_range(origin + pd.Timedelta(days=1), config.FORECAST_END, freq="D")
    log.info(
        "Final model '%s' trained on %s -> %s (%d days); forecasting %d days ahead",
        model_name, y.index[0].date(), origin.date(), len(y), len(horizon_dates),
    )
    if (config.FORECAST_START - origin).days > 1:
        log.warning(
            "Data ends on %s, so the forecast starts %d days before January. "
            "Re-run on 30/31 Dec 2026 for the final submission.",
            origin.date(), (config.FORECAST_START - origin).days - 1,
        )
    forecast = model.forecast(y, horizon_dates)
    jan = forecast.loc[config.FORECAST_START: config.FORECAST_END]

    level = current_level(y)
    if backtest_predictions is not None:
        q_lo, q_hi = interval_quantiles(backtest_predictions, model_name)
    else:
        q_lo, q_hi = -0.5, 0.5
    lower = (jan + q_lo * level).clip(lower=0)
    upper = (jan + q_hi * level).clip(lower=0)

    submission = pd.DataFrame(
        {"date": pd.DatetimeIndex(jan.index).astype("datetime64[ns]"), "kpi": config.KPI_NAME, "prediction": jan.to_numpy().astype("float64")}
    )
    validate_submission(submission)

    detailed = pd.DataFrame(
        {
            "date": jan.index.date,
            "weekday": jan.index.day_name(),
            "prediction_eur_per_mwh": jan.round(2).to_numpy(),
            "lower_80_eur_per_mwh": lower.round(2).to_numpy(),
            "upper_80_eur_per_mwh": upper.round(2).to_numpy(),
            "savings_eur_per_charge": (jan / 1000 * config.KWH_PER_CHARGE).round(2).to_numpy(),
        }
    )
    detailed.attrs.update(model=model_name, origin=str(origin.date()))

    deadline_passed = pd.Timestamp.now(tz=config.TIMEZONE).tz_localize(None).normalize() > config.DATA_CUTOFF
    target = paths.submission
    if target.exists() and deadline_passed and not overwrite:
        target = paths.submission_rerun
        log.warning("Submission deadline has passed - keeping the submitted %s, writing %s instead.",
                    paths.submission.name, target.name)
    submission.to_parquet(target, index=False)
    detailed.to_csv(paths.predictions_detailed, index=False)
    log.info("Wrote %s (31 rows) and %s", target, paths.predictions_detailed)

    _plot_forecast(paths, y, forecast, jan, lower, upper, model_name)
    _plot_calendar(paths, jan)
    return detailed


def _plot_forecast(paths, y, full_forecast, jan, lower, upper, model_name) -> None:
    apply_style()
    hist = y.iloc[-120:]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(hist.index, hist.values, color=BLUE, linewidth=1.6, label="Actual spread (history)")
    gap = full_forecast.loc[: config.FORECAST_START - pd.Timedelta(days=1)]
    if len(gap):
        bridge = pd.concat([gap, jan.iloc[:1]])
        ax.plot(bridge.index, bridge.values, color=ORANGE, linewidth=1.2, linestyle=":", label="Forecast before January (not submitted)")
    ax.fill_between(jan.index, lower, upper, color=BAND, alpha=0.12, linewidth=0, label="80 % prediction interval")
    ax.plot(jan.index, jan.values, color=ORANGE, linewidth=2, marker="o", markersize=3.5, label=f"Forecast ({model_name})")
    ax.axvline(config.FORECAST_START - pd.Timedelta(hours=12), color="#999999", linewidth=1, linestyle="--")
    ax.set_ylabel("EUR/MWh")
    ax.set_title("Forecast of the smart-charging spread, January 2027")
    subtitle(ax, f"Trained on data up to {y.index[-1].date()}")
    ax.legend(loc="upper left")
    save(fig, paths.figures / "07_forecast_january_2027.png")


def _plot_calendar(paths, jan: pd.Series) -> None:
    """January 2027 as a calendar: which days are worth charging smart the most?"""
    from .features import is_holiday

    apply_style()
    eur = jan / 1000 * config.KWH_PER_CHARGE
    first_dow = jan.index[0].day_of_week
    n_weeks = int(np.ceil((first_dow + len(jan)) / 7))
    grid = np.full((n_weeks, 7), np.nan)
    for d, v in eur.items():
        pos = first_dow + d.day - 1
        grid[pos // 7, pos % 7] = v
    fig, ax = plt.subplots(figsize=(9, 1.1 * n_weeks + 1.2))
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=np.nanmax(grid) * 1.8, aspect="auto")
    holidays = set(jan.index[is_holiday(jan.index)])
    for d, v in eur.items():
        pos = first_dow + d.day - 1
        r, c = pos // 7, pos % 7
        color = "#191919"
        label = f"{d.day}" + (" (holiday)" if d in holidays else "")
        ax.text(c, r - 0.22, label, ha="center", va="center", fontsize=8, color=color)
        ax.text(c, r + 0.15, f"{v:.2f} EUR", ha="center", va="center", fontsize=10, fontweight="bold", color=color)
    for c, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
        ax.text(c, -0.75, name, ha="center", va="center", fontsize=10, color="#666666")
    ax.set_ylim(n_weeks - 0.5, -1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.0, 1.07, "January 2027: predicted saving per charge from smart charging", fontsize=13,
             fontweight="bold", color="#191919", ha="left", va="bottom", transform=ax.transAxes)
    fig.text(0.0, 1.03, "44 kWh charge, before VAT; darker = smart charging pays off more", fontsize=9,
             color="#666666", ha="left", va="bottom", transform=ax.transAxes)
    save(fig, paths.figures / "07b_january_2027_savings_calendar.png")


def load_submission(paths: Paths) -> pd.DataFrame | None:
    if not paths.submission.exists():
        return None
    sub = pd.read_parquet(paths.submission)
    sub["date"] = pd.to_datetime(sub["date"])
    return sub


def live_check(paths: Paths, daily: pd.DataFrame) -> dict | None:
    """After 1 Jan 2027: compare the submitted forecast with the real values so far."""
    sub = load_submission(paths)
    if sub is None:
        return None
    actual = daily[config.KPI_NAME].reindex(pd.DatetimeIndex(sub["date"]))
    have = actual.notna().to_numpy()
    if not have.any():
        return None
    pred = sub["prediction"].to_numpy()
    err = pred[have] - actual.to_numpy()[have]
    result = {
        "n_days_known": int(have.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
    }
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(sub["date"], pred, color=ORANGE, linewidth=2, marker="o", markersize=3.5, label="Submitted forecast")
    ax.plot(actual.index[have], actual.to_numpy()[have], color=BLUE, linewidth=2, marker="o", markersize=3.5, label="Actual")
    ax.set_ylabel("EUR/MWh")
    ax.set_title("January 2027: forecast vs. reality")
    subtitle(ax, f"{result['n_days_known']} days known so far, MAE = {result['mae']:.1f} EUR/MWh")
    ax.legend(loc="upper left")
    save(fig, paths.figures / "08_january_2027_forecast_vs_actual.png")
    return result
