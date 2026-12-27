"""Step 4 - Evaluation: time-series backtesting ("pretend it is the past").

Two kinds of folds simulate the real task:

* January folds  - origin 31 Dec of year Y-1, forecast 1-31 Jan of year Y
                   (exactly the situation on 31 Dec 2026).
* Rolling folds  - origin = last day of a month, forecast the whole next month,
                   for the most recent months before the cutoff.

Models only see data up to the fold origin. Errors are reported as

* MAE  (EUR/MWh) - mean absolute error, main error measure
* RMSE (EUR/MWh) - penalises large misses
* Bias (EUR/MWh) - mean(forecast - actual), >0 means over-forecasting
* relMAE         - MAE / MAE of the seasonal naive forecast in the same fold.
                   Scale-free, so calm and crisis periods count equally.
                   relMAE < 1 means "better than same weekday last week".

MAPE is deliberately not used: the KPI can be close to zero on windy days,
which makes percentage errors explode.

The final model has the lowest selection score = 0.5 x relMAE(all folds) + 0.5 x relMAE(January folds):
the task is a January forecast, but there are only a few past Januaries, so all folds count too.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .features import current_level
from .models import ENSEMBLE_MEMBERS, ForecastModel, get_models

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fold:
    name: str
    kind: str  # "january" or "rolling"
    origin: pd.Timestamp
    targets: pd.DatetimeIndex


def make_folds(y: pd.Series, n_rolling: int = 24, min_history_days: int = 365) -> list[Fold]:
    first, last = y.index[0], y.index[-1]
    folds: list[Fold] = []
    # January folds
    for year in range(first.year + 1, last.year + 1):
        origin = pd.Timestamp(f"{year - 1}-12-31")
        targets = pd.date_range(f"{year}-01-01", f"{year}-01-31", freq="D")
        if (origin - first).days >= min_history_days and targets[-1] <= last:
            folds.append(Fold(f"Jan {year}", "january", origin, targets))
    # Rolling monthly folds (most recent complete months), skipping Januaries
    month_starts = pd.date_range(first + pd.offsets.MonthBegin(1), last, freq="MS")
    rolling = []
    for ms in month_starts:
        me = ms + pd.offsets.MonthEnd(0)
        origin = ms - pd.Timedelta(days=1)
        if me > last or ms.month == 1 or (origin - first).days < min_history_days:
            continue
        rolling.append(Fold(ms.strftime("%b %Y"), "rolling", origin, pd.date_range(ms, me, freq="D")))
    folds.extend(rolling[-n_rolling:] if n_rolling > 0 else [])
    return sorted(folds, key=lambda f: f.origin)


def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
    }


def run_backtest(
    y: pd.Series,
    models: dict[str, ForecastModel] | None = None,
    folds: list[Fold] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all models on all folds.

    Returns (predictions, fold_metrics, summary).
    """
    models = models or get_models()
    folds = folds if folds is not None else make_folds(y)
    if not folds:
        raise ValueError("No backtest folds available - not enough history.")
    log.info("Backtesting %d models on %d folds", len(models), len(folds))

    pred_rows, metric_rows = [], []
    for k, fold in enumerate(folds, 1):
        y_train = y.loc[: fold.origin]
        actual = y.reindex(fold.targets)
        level = current_level(y_train)
        fold_preds: dict[str, pd.Series] = {}
        t0 = time.time()
        for name, model in models.items():
            if name == "ensemble" and all(m in fold_preds for m in ENSEMBLE_MEMBERS):
                pred = pd.concat([fold_preds[m] for m in ENSEMBLE_MEMBERS], axis=1).mean(axis=1)
            else:
                pred = model.forecast(y_train, fold.targets)
            fold_preds[name] = pred
        log.info("  fold %2d/%d %-9s (%s) done in %.1fs", k, len(folds), fold.name, fold.kind, time.time() - t0)

        base_mae = _metrics(actual.to_numpy(), fold_preds[config.BASELINE_MODEL].to_numpy())["mae"]
        for name, pred in fold_preds.items():
            m = _metrics(actual.to_numpy(), pred.to_numpy())
            m.update(
                fold=fold.name, kind=fold.kind, origin=fold.origin, model=name,
                rel_mae=m["mae"] / base_mae if base_mae > 0 else np.nan,
                level=level,
            )
            metric_rows.append(m)
            pred_rows.append(
                pd.DataFrame(
                    {
                        "fold": fold.name, "kind": fold.kind, "origin": fold.origin,
                        "date": fold.targets, "horizon": (fold.targets - fold.origin).days,
                        "model": name, "actual": actual.to_numpy(), "prediction": pred.to_numpy(),
                        "level_at_origin": level,
                    }
                )
            )

    predictions = pd.concat(pred_rows, ignore_index=True)
    fold_metrics = pd.DataFrame(metric_rows)
    summary = summarise(fold_metrics)
    return predictions, fold_metrics, summary


def _gmean(x: pd.Series) -> float:
    x = x.dropna()
    x = x[x > 0]
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def summarise(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in fold_metrics.groupby("model"):
        jan = g[g["kind"] == "january"]
        rows.append(
            {
                "model": model,
                "rel_mae_all": _gmean(g["rel_mae"]),
                "rel_mae_january": _gmean(jan["rel_mae"]) if len(jan) else np.nan,
                "mae_all": g["mae"].mean(),
                "mae_january": jan["mae"].mean() if len(jan) else np.nan,
                "rmse_all": g["rmse"].mean(),
                "bias_all": g["bias"].mean(),
                "n_folds": len(g),
                "share_folds_beating_baseline": float((g["rel_mae"] < 1).mean()),
            }
        )
    summary = pd.DataFrame(rows)
    # Selection score: the task is a January forecast, so January folds count half;
    # the other half (all folds) keeps the choice robust, as there are only a few Januaries.
    summary["selection_score"] = np.where(
        summary["rel_mae_january"].notna(),
        0.5 * summary["rel_mae_all"] + 0.5 * summary["rel_mae_january"],
        summary["rel_mae_all"],
    )
    summary = summary.sort_values("selection_score").reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return summary


def best_model_name(summary: pd.DataFrame) -> str:
    key = "selection_score" if "selection_score" in summary else "rel_mae_all"
    return str(summary.sort_values(key).iloc[0]["model"])


def evaluate(paths: Paths, y: pd.Series, fast: bool = False) -> pd.DataFrame:
    folds = make_folds(y, n_rolling=4 if fast else 24)
    if fast:
        jan = [f for f in folds if f.kind == "january"][-2:]
        rol = [f for f in folds if f.kind == "rolling"]
        folds = sorted(jan + rol, key=lambda f: f.origin)
    predictions, fold_metrics, summary = run_backtest(y, folds=folds)
    predictions.to_parquet(paths.backtest_predictions, index=False)
    fold_metrics.to_csv(paths.backtest_folds, index=False)
    summary.to_csv(paths.backtest_summary, index=False)
    log.info("Backtest summary (lower relMAE is better):\n%s", summary.round(3).to_string(index=False))
    return summary
