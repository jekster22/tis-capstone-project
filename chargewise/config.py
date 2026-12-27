"""Central configuration for the ChargeWise project.

Every constant that defines the business problem, the KPI or the forecast
window lives here, so the definition used for training, forecasting and
verification is always the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Market / data definition
# ---------------------------------------------------------------------------
BIDDING_ZONE = "AT"  # ENTSO-E bidding zone Austria
TIMEZONE = "Europe/Vienna"  # calendar days and hours are defined in local time
# Austria has had its own day-ahead price since the DE-AT-LU split on 1 Oct 2018.
HISTORY_START = pd.Timestamp("2018-10-01", tz=TIMEZONE)

# ---------------------------------------------------------------------------
# KPI definition (see docs/02_kpi_definition.md)
# ---------------------------------------------------------------------------
KPI_NAME = "smart_charging_spread_eur_per_mwh"
EVENING_HOURS = (18, 19, 20, 21)  # hours starting 18:00-21:00 -> window 18:00-22:00
N_CHEAPEST_HOURS = 4  # one typical charge: 11 kW wallbox x 4 h
MIN_HOURS_PER_DAY = 23  # a valid day needs (almost) all hours; DST days have 23/25
KWH_PER_CHARGE = 44  # 11 kW x 4 h, used to translate the KPI into EUR per charge

# ---------------------------------------------------------------------------
# Forecast window
# ---------------------------------------------------------------------------
FORECAST_START = pd.Timestamp("2027-01-01")
FORECAST_END = pd.Timestamp("2027-01-31")
# Last calendar day that may be used for training the final model. Predictions
# must be submitted before 1 Jan 2027, so nothing after 31 Dec 2026 is used,
# even if the pipeline is re-run later (e.g. for the presentation).
DATA_CUTOFF = pd.Timestamp("2026-12-31")

# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
LEVEL_WINDOW = 28  # days used to compute the "current level" used for scaling
BASELINE_MODEL = "seasonal_naive_7"  # reference model for relative errors
INTERVAL_QUANTILES = (0.10, 0.90)  # 80 % prediction interval


@dataclass(frozen=True)
class Paths:
    """All input/output locations, relative to one root folder."""

    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.root / "reports" / "figures"

    @property
    def predictions(self) -> Path:
        return self.root / "predictions"

    # --- files -------------------------------------------------------------
    @property
    def raw_prices(self) -> Path:
        return self.raw / "day_ahead_prices_AT.parquet"

    @property
    def raw_metadata(self) -> Path:
        return self.raw / "metadata.json"

    @property
    def hourly_prices(self) -> Path:
        return self.processed / "hourly_prices_AT.parquet"

    @property
    def daily_kpi(self) -> Path:
        return self.processed / "daily_kpi.parquet"

    @property
    def backtest_predictions(self) -> Path:
        return self.reports / "backtest_predictions.parquet"

    @property
    def backtest_folds(self) -> Path:
        return self.reports / "backtest_fold_metrics.csv"

    @property
    def backtest_summary(self) -> Path:
        return self.reports / "backtest_summary.csv"

    @property
    def submission(self) -> Path:
        return self.predictions / "predictions.parquet"

    @property
    def submission_rerun(self) -> Path:
        return self.predictions / "predictions_rerun.parquet"

    @property
    def predictions_detailed(self) -> Path:
        return self.predictions / "predictions_detailed.csv"

    @property
    def results_summary(self) -> Path:
        return self.reports / "results_summary.md"

    def ensure(self) -> "Paths":
        for folder in (self.raw, self.processed, self.reports, self.figures, self.predictions):
            folder.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(demo: bool = False, root: Path | None = None) -> Paths:
    """Return the project paths.

    Demo runs (synthetic data) write to ``demo_output/`` so they can never be
    confused with the real results.
    """
    if root is not None:
        return Paths(Path(root)).ensure()
    base = PROJECT_ROOT / "demo_output" if demo else PROJECT_ROOT
    return Paths(base).ensure()
