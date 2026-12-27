"""Step 6 - Reporting: backtest figures and ``reports/results_summary.md``.

The summary collects every number needed for the presentation in one place.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .models import get_models
from .plotting import BLUE, ORANGE, TEXT_2, apply_style, plt, save, subtitle

log = logging.getLogger(__name__)


def plot_backtest(paths: Paths, summary: pd.DataFrame, predictions: pd.DataFrame, best: str) -> None:
    apply_style()
    summary = summary.copy()
    if "selection_score" not in summary:
        summary["selection_score"] = summary["rel_mae_all"]
    s = summary.sort_values("selection_score", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [ORANGE if m == best else BLUE for m in s["model"]]
    ax.barh(s["model"], s["selection_score"], color=colors, height=0.6)
    ax.axvline(1.0, color="#999999", linewidth=1, linestyle="--")
    for y, v in enumerate(s["selection_score"]):
        ax.text(v, y, f" {v:.2f}", va="center", fontsize=9, color=TEXT_2)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Error relative to 'same weekday last week' (lower is better, 1 = baseline)")
    ax.set_title("Backtest: which model forecasts best?")
    subtitle(ax, f"Score = average of all {int(s['n_folds'].max())} backtest folds and the past Januaries; chosen model in orange")
    save(fig, paths.figures / "06_backtest_model_comparison.png")

    jan = predictions[predictions["kind"] == "january"]
    if not jan.empty:
        last_fold = jan.sort_values("origin")["fold"].iloc[-1]
        f = jan[jan["fold"] == last_fold]
        actual = f[f["model"] == best].set_index("date")["actual"]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(actual.index, actual.values, color=BLUE, linewidth=2, marker="o", markersize=3.5, label="Actual")
        ax.plot(actual.index, f[f["model"] == best]["prediction"].to_numpy(), color=ORANGE, linewidth=2,
                marker="o", markersize=3.5, label=f"Forecast: {best}")
        ax.set_ylabel("EUR/MWh")
        import matplotlib.dates as mdates

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_title(f"Backtest example: {last_fold}, forecast made on 31 Dec")
        subtitle(ax, "The real situation we face for January 2027, one year earlier")
        ax.legend(loc="upper left")
        save(fig, paths.figures / "06b_backtest_last_january.png")


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:.2f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(
    paths: Paths,
    data_report: dict,
    eda_stats: dict,
    summary: pd.DataFrame,
    best: str,
    forecast: pd.DataFrame,
    live: dict | None,
    demo: bool,
    diag: dict | None = None,
) -> None:
    meta = json.loads(paths.raw_metadata.read_text(encoding="utf-8")) if paths.raw_metadata.exists() else {}
    descriptions = {name: m.description for name, m in get_models().items()}
    best_row = summary[summary["model"] == best].iloc[0]
    base_row = summary[summary["model"] == config.BASELINE_MODEL].iloc[0]
    improvement = (1 - best_row["rel_mae_all"]) * 100

    summary = summary.copy()
    if "selection_score" not in summary:
        summary["selection_score"] = summary["rel_mae_all"]
    table = summary[["rank", "model", "selection_score", "rel_mae_all", "rel_mae_january", "mae_all", "mae_january",
                     "bias_all", "share_folds_beating_baseline"]].copy()
    table.columns = ["Rank", "Model", "Selection score", "relMAE (all)", "relMAE (Jan)", "MAE all (EUR/MWh)",
                     "MAE Jan (EUR/MWh)", "Bias", "Share of folds beating baseline"]

    fc = forecast.copy()
    lines = []
    if demo:
        lines += ["> **DEMO RUN ON SYNTHETIC DATA - these numbers are NOT real results.**", ""]
    lines += [
        "# ChargeWise - results summary",
        "",
        f"_Generated {pd.Timestamp.now(tz=config.TIMEZONE).strftime('%Y-%m-%d %H:%M')} (Vienna time)._",
        "",
        "## 1. Data",
        "",
        f"- Source: {meta.get('attribution', meta.get('source', 'n/a'))}",
        f"- Bidding zone: {config.BIDDING_ZONE}, unit EUR/MWh",
        f"- Days covered: {data_report.get('first_day')} -> {data_report.get('last_day')} "
        f"({data_report.get('n_days')} days, {data_report.get('n_valid_days')} with a valid KPI)",
        f"- Raw price values: {data_report.get('n_raw_values'):,}; negative prices: {data_report.get('n_negative_prices'):,}; "
        f"price range {data_report.get('min_price'):.1f} to {data_report.get('max_price'):.1f} EUR/MWh",
        "",
        "## 2. The KPI in numbers",
        "",
        f"- Average spread, all history: **{eda_stats['kpi_mean_all']:.1f} EUR/MWh** (median {eda_stats['kpi_median_all']:.1f})",
        f"- Average spread, last 365 days: **{eda_stats['kpi_mean_last_365d']:.1f} EUR/MWh** "
        f"= about **{eda_stats['savings_eur_per_charge_mean_last_365d']:.2f} EUR saved per 44 kWh charge**",
        f"- Average spread, last 28 days: {eda_stats['kpi_mean_last_28d']:.1f} EUR/MWh",
        f"- Highest spread: {eda_stats['kpi_max']:.1f} EUR/MWh on {eda_stats['kpi_max_date']}",
        "- Average January spread per year: "
        + ", ".join(f"{y}: {v:.1f}" for y, v in eda_stats.get("january_mean_by_year", {}).items()),
        "- Median spread by weekday in winter (Nov-Feb, last 3 winters): "
        + ", ".join(f"{d}: {v:.1f}" for d, v in eda_stats.get("median_by_weekday_winter", {}).items()),
        "",
        "## 3. Model comparison (backtest)",
        "",
        "relMAE = error divided by the error of the 'same weekday last week' baseline in the same period "
        "(geometric mean over folds). Below 1 = better than the baseline. "
        "Selection score = 0.5 x relMAE(all) + 0.5 x relMAE(Jan); lowest wins.",
        "",
        _md_table(table),
        "",
        "Model descriptions:",
        "",
    ]
    lines += [f"- `{name}`: {desc}" for name, desc in descriptions.items()]
    lines += [
        "",
        f"**Chosen model: `{best}`** - error {improvement:.0f} % lower than the seasonal naive baseline over all folds "
        f"(average MAE {best_row['mae_all']:.1f} vs {base_row['mae_all']:.1f} EUR/MWh).",
        "",
        "## 4. Forecast for January 2027",
        "",
        f"- Average predicted spread: **{fc['prediction_eur_per_mwh'].mean():.1f} EUR/MWh** "
        f"= **{fc['savings_eur_per_charge'].mean():.2f} EUR saved per 44 kWh charge** (before VAT)",
        f"- Best day for smart charging: {fc.loc[fc['prediction_eur_per_mwh'].idxmax(), 'date']} "
        f"({fc['prediction_eur_per_mwh'].max():.1f} EUR/MWh)",
        f"- Smallest benefit: {fc.loc[fc['prediction_eur_per_mwh'].idxmin(), 'date']} "
        f"({fc['prediction_eur_per_mwh'].min():.1f} EUR/MWh)",
        "",
        _md_table(fc.assign(date=fc["date"].astype(str))),
        "",
    ]
    if diag:
        pk = diag["perfect_knowledge"]
        cov = diag["interval_coverage"]
        h = diag["mae_by_horizon"]
        lines += [
            "## 5. Accuracy diagnostics",
            "",
            "**Error by forecast horizon** (MAE, EUR/MWh, all folds) - figure 09:",
            "",
            _md_table(pd.DataFrame({"Horizon": list(h[best].keys()),
                                    best: list(h[best].values()),
                                    config.BASELINE_MODEL: list(h[config.BASELINE_MODEL].values())})),
            "",
            "**How good could it get?** Forecasts that know each month's true average in advance "
            "(impossible in reality) - figure 10:",
            "",
            _md_table(pd.DataFrame({
                "Forecast": ["Baseline (same weekday last week)", f"Our model ({best})",
                             "Perfect monthly average + our pattern", "Perfect monthly average, flat"],
                **{("MAE past Januaries" if sc == "january" else "MAE all folds"):
                   [pk[sc]["baseline"], pk[sc]["our_model"], pk[sc]["perfect_level_our_pattern"], pk[sc]["perfect_level_flat"]]
                   for sc in pk},
            })),
            "",
            "- Even a perfect monthly level would reduce our error by at most "
            + ", ".join(f"{pk[sc]['max_gain_from_perfect_level_pct']:.0f} % ({'past Januaries' if sc == 'january' else 'all folds'})" for sc in pk)
            + ". The rest is day-to-day noise (wind, cold snaps) that cannot be known weeks ahead.",
            f"- 80 % prediction interval, out-of-sample coverage: {cov['all'] * 100:.0f} % of days overall"
            + (f", {cov['january'] * 100:.0f} % in past Januaries" if cov.get("january") is not None else "")
            + f" (target {cov['target'] * 100:.0f} %).",
            f"- Monthly average in past Januaries off by {diag['january_monthly_level_abs_error_pct']['our_model']:.0f} % on average "
            f"(baseline {diag['january_monthly_level_abs_error_pct']['baseline']:.0f} %): "
            + ", ".join(f"{f}: {v['error_pct']:+.0f} %" for f, v in diag["january_monthly_level"].items()),
            "",
        ]
    if live:
        lines += [
            "## 6. Reality check (January 2027 so far)",
            "",
            f"- Days with known actual values: {live['n_days_known']}",
            f"- MAE {live['mae']:.1f} EUR/MWh, RMSE {live['rmse']:.1f}, bias {live['bias']:+.1f}",
            "- Figure: `reports/figures/08_january_2027_forecast_vs_actual.png`",
            "",
        ]
    lines += [
        "## Figures",
        "",
    ]
    lines += [f"- `reports/figures/{p.name}`" for p in sorted(paths.figures.glob("*.png"))]
    paths.results_summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", paths.results_summary)
