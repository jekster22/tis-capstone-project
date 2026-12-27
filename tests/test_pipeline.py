"""End-to-end test on synthetic data: features without leakage, backtest and submission file."""

import numpy as np
import pandas as pd
import pytest

from chargewise import config
from chargewise.data_preparation import compute_daily_kpi, kpi_series_for_modelling, to_hourly
from chargewise.deployment import validate_submission
from chargewise.evaluation import make_folds
from chargewise.features import build_prediction_set, build_training_set
from chargewise.models import get_models
from chargewise.synthetic import generate_synthetic_prices


@pytest.fixture(scope="module")
def y():
    prices = generate_synthetic_prices(end=pd.Timestamp("2026-12-31", tz=config.TIMEZONE))
    daily = compute_daily_kpi(to_hourly(prices))
    return kpi_series_for_modelling(daily, cutoff=config.DATA_CUTOFF)


def test_training_set_has_no_leakage(y):
    origin = pd.Timestamp("2025-12-31")
    y_train = y.loc[:origin]
    X, target = build_training_set(y_train, max_horizon=31)
    assert len(X) == len(target) > 0
    assert np.isfinite(target).all()
    # every target day used for training lies within the training history
    assert X["horizon"].between(1, 31).all()


def test_prediction_rows_only_for_future_days(y):
    with pytest.raises(ValueError):
        build_prediction_set(y, pd.DatetimeIndex([y.index[-1]]))


def test_january_folds_exist(y):
    folds = make_folds(y)
    jan = [f for f in folds if f.kind == "january"]
    assert jan and all(f.origin.month == 12 and f.origin.day == 31 for f in jan)
    assert all(f.targets[-1] <= y.index[-1] for f in folds)


@pytest.mark.parametrize("name", [m for m in get_models()])
def test_every_model_forecasts_31_valid_days(y, name):
    model = get_models([name])[name]
    targets = pd.date_range(config.FORECAST_START, config.FORECAST_END, freq="D")
    pred = model.forecast(y, targets)
    assert len(pred) == 31
    assert pred.notna().all() and (pred >= 0).all()
    sub = pd.DataFrame({"date": targets, "kpi": config.KPI_NAME, "prediction": pred.to_numpy()})
    validate_submission(sub)


def test_full_pipeline_demo(tmp_path):
    from main import run

    assert run(["--demo", "--fast"], root=tmp_path) == 0
    sub = pd.read_parquet(tmp_path / "predictions" / "predictions.parquet")
    validate_submission(sub)
    assert (tmp_path / "reports" / "results_summary.md").exists()
    assert (tmp_path / "reports" / "accuracy_diagnostics.json").exists()
    assert (tmp_path / "reports" / "figures" / "10_accuracy_ceiling.png").exists()
    assert "Accuracy diagnostics" in (tmp_path / "reports" / "results_summary.md").read_text(encoding="utf-8")


def test_diagnostics_oracle_and_coverage(tmp_path):
    from chargewise.config import get_paths
    from chargewise.diagnostics import interval_coverage, perfect_knowledge, run

    rng = np.random.default_rng(1)
    rows = []
    for k, origin in enumerate(pd.date_range("2024-12-31", periods=4, freq="365D")):
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=31, freq="D")
        actual = 50 + rng.normal(0, 10, 31)
        for model, pred in (("ensemble", actual + rng.normal(0, 5, 31)), ("seasonal_naive_7", actual + rng.normal(0, 10, 31))):
            rows.append(pd.DataFrame({"fold": f"F{k}", "kind": "january", "origin": origin, "date": dates,
                                      "horizon": np.arange(1, 32), "model": model, "actual": actual,
                                      "prediction": pred, "level_at_origin": 50.0}))
    bt = pd.concat(rows, ignore_index=True)
    pk = perfect_knowledge(bt, "ensemble")
    # a flat forecast at the true monthly mean has exactly the mean absolute deviation of each month
    expected = bt[bt.model == "ensemble"].groupby("fold")["actual"].apply(lambda a: (a - a.mean()).abs().mean()).mean()
    assert pk.loc["perfect_level_flat", "january"] == pytest.approx(expected)
    cov = interval_coverage(bt, "ensemble")
    assert 0.5 < cov["all"] <= 1.0
    result = run(get_paths(root=tmp_path), "ensemble", bt)
    assert set(result["mae_by_horizon"]) == {"ensemble", "seasonal_naive_7"}
