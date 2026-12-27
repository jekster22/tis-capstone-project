"""Step 3 - Forecasting models.

Every model has the same interface::

    model.forecast(y_train, target_dates) -> pd.Series

``y_train`` is the gap-free daily KPI up to the forecast origin and
``target_dates`` are the future days to predict. Models never see data after
the origin.

Models (from simple to advanced):

* naive_last            - tomorrow = today
* seasonal_naive_7      - same weekday last week (the reference baseline)
* weekday_profile_4w    - mean of the same weekday over the last 4 weeks
* holt_winters          - exponential smoothing with weekly seasonality (log scale)
* sarima                - SARIMA(1,0,1)(1,0,1)[7] on log scale
* huber_direct          - robust linear regression, direct multi-horizon
* gbm_direct            - gradient boosting (absolute-error loss), direct multi-horizon
* ensemble              - average of gbm_direct, holt_winters and sarima (one ML + two statistical models)
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import build_prediction_set, build_training_set, effective_weekday

log = logging.getLogger(__name__)


class ForecastModel:
    name = "base"
    description = ""

    def forecast(self, y_train: pd.Series, target_dates: pd.DatetimeIndex) -> pd.Series:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _finish(values, target_dates) -> pd.Series:
        out = pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(target_dates))
        return out.clip(lower=0.0)  # the KPI can never be negative


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class NaiveLast(ForecastModel):
    name = "naive_last"
    description = "Every future day equals the last observed day"

    def forecast(self, y_train, target_dates):
        return self._finish(np.full(len(target_dates), y_train.iloc[-1]), target_dates)


class SeasonalNaive7(ForecastModel):
    name = "seasonal_naive_7"
    description = "Same weekday of the last observed week"

    def forecast(self, y_train, target_dates):
        last_week = y_train.iloc[-7:]
        by_weekday = dict(zip(last_week.index.day_of_week, last_week.to_numpy()))
        return self._finish([by_weekday[d.day_of_week] for d in target_dates], target_dates)


class WeekdayProfile4w(ForecastModel):
    name = "weekday_profile_4w"
    description = "Mean of the same weekday over the last 4 weeks (holidays treated as Sundays)"

    def forecast(self, y_train, target_dates):
        last = y_train.iloc[-28:]
        eff_hist = effective_weekday(last.index)
        profile = {w: last.to_numpy()[eff_hist == w].mean() for w in range(7) if (eff_hist == w).any()}
        fallback = last.mean()
        eff_target = effective_weekday(pd.DatetimeIndex(target_dates))
        return self._finish([profile.get(w, fallback) for w in eff_target], target_dates)


# ---------------------------------------------------------------------------
# Statistical models
# ---------------------------------------------------------------------------
class HoltWinters(ForecastModel):
    name = "holt_winters"
    description = "Exponential smoothing, damped trend + weekly seasonality, on log scale"
    window = 730

    def forecast(self, y_train, target_dates):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        y = np.log1p(y_train.iloc[-self.window:].clip(lower=0))
        steps = (pd.DatetimeIndex(target_dates)[-1] - y_train.index[-1]).days
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ExponentialSmoothing(
                    y.to_numpy(), trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
                ).fit(optimized=True)
                path = fit.forecast(steps)
        except Exception as exc:  # pragma: no cover - fallback keeps the pipeline running
            log.warning("Holt-Winters failed (%s), falling back to seasonal naive", exc)
            return SeasonalNaive7().forecast(y_train, target_dates)
        full = pd.Series(np.expm1(path), index=pd.date_range(y_train.index[-1] + pd.Timedelta(days=1), periods=steps))
        return self._finish(full.loc[pd.DatetimeIndex(target_dates)].to_numpy(), target_dates)


class Sarima(ForecastModel):
    name = "sarima"
    description = "SARIMA(1,0,1)(1,0,1)[7] with constant, on log scale"
    window = 730

    def forecast(self, y_train, target_dates):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = np.log1p(y_train.iloc[-self.window:].clip(lower=0))
        steps = (pd.DatetimeIndex(target_dates)[-1] - y_train.index[-1]).days
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = SARIMAX(
                    y.to_numpy(), order=(1, 0, 1), seasonal_order=(1, 0, 1, 7), trend="c"
                ).fit(disp=False, maxiter=200)
                path = fit.forecast(steps)
        except Exception as exc:  # pragma: no cover
            log.warning("SARIMA failed (%s), falling back to seasonal naive", exc)
            return SeasonalNaive7().forecast(y_train, target_dates)
        full = pd.Series(np.expm1(path), index=pd.date_range(y_train.index[-1] + pd.Timedelta(days=1), periods=steps))
        return self._finish(full.loc[pd.DatetimeIndex(target_dates)].to_numpy(), target_dates)


# ---------------------------------------------------------------------------
# Machine learning: direct multi-horizon models on level-scaled features
# ---------------------------------------------------------------------------
class _DirectModel(ForecastModel):
    def _make_estimator(self):  # pragma: no cover
        raise NotImplementedError

    def forecast(self, y_train, target_dates):
        target_dates = pd.DatetimeIndex(target_dates)
        max_h = int((target_dates[-1] - y_train.index[-1]).days)
        X, target = build_training_set(y_train, max_horizon=max(max_h, 1))
        estimator = self._make_estimator()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(X, target)
        X_new, level = build_prediction_set(y_train, target_dates)
        ratio = estimator.predict(X_new[X.columns])
        return self._finish(ratio * level, target_dates)


class HuberDirect(_DirectModel):
    name = "huber_direct"
    description = "Robust (Huber) linear regression on calendar + recent-level features"

    def _make_estimator(self):
        return make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=2000))


class GBMDirect(_DirectModel):
    name = "gbm_direct"
    description = "Gradient boosting (absolute-error loss) on calendar + recent-level features"

    def _make_estimator(self):
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=config.RANDOM_STATE,
        )


ENSEMBLE_MEMBERS = ("gbm_direct", "holt_winters", "sarima")


class Ensemble(ForecastModel):
    name = "ensemble"
    description = "Average of gbm_direct, holt_winters and sarima (ML and statistical models make different errors)"

    def __init__(self):
        self.members = [GBMDirect(), HoltWinters(), Sarima()]

    def forecast(self, y_train, target_dates):
        preds = [m.forecast(y_train, target_dates) for m in self.members]
        return self._finish(np.mean(np.vstack([p.to_numpy() for p in preds]), axis=0), target_dates)


MODEL_CLASSES = [
    NaiveLast,
    SeasonalNaive7,
    WeekdayProfile4w,
    HoltWinters,
    Sarima,
    HuberDirect,
    GBMDirect,
    Ensemble,
]


def get_models(names: list[str] | None = None) -> dict[str, ForecastModel]:
    models = {cls.name: cls() for cls in MODEL_CLASSES}
    if names:
        unknown = set(names) - set(models)
        if unknown:
            raise ValueError(f"Unknown model(s): {sorted(unknown)}. Available: {sorted(models)}")
        models = {n: models[n] for n in names}
    return models
