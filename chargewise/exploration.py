"""Step 2c - Exploratory data analysis.

Creates the figures in ``reports/figures`` that explain the data and the KPI,
and returns key statistics used in the results summary.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .features import effective_weekday
from .plotting import AQUA, BLUE, ORANGE, TEXT_2, apply_style, plt, save, subtitle

log = logging.getLogger(__name__)
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun/Hol"]


def explore(paths: Paths, hourly: pd.Series, daily: pd.DataFrame) -> dict:
    apply_style()
    kpi = daily[config.KPI_NAME]
    stats: dict = {}

    # 1) KPI over time -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(kpi.index, kpi, color=BLUE, linewidth=0.7, alpha=0.55, label="Daily spread")
    ax.plot(kpi.index, kpi.rolling(28, min_periods=7).mean(), color=ORANGE, linewidth=2, label="28-day average")
    ax.set_ylabel("EUR/MWh")
    ax.set_title("Smart-charging spread in Austria, every day since Oct 2018")
    subtitle(ax, "Evening price (18-22h) minus the 4 cheapest hours of the same day")
    ax.legend(loc="upper left")
    save(fig, paths.figures / "01_kpi_over_time.png")

    # 2) Average daily price profile (last 12 months, winter vs. summer) --
    recent = hourly[hourly.index >= hourly.index.max() - pd.Timedelta(days=365)]
    month = recent.index.month
    winter = recent[np.isin(month, [11, 12, 1, 2])]
    summer = recent[np.isin(month, [5, 6, 7, 8])]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(17.5, 21.5, color=ORANGE, alpha=0.10, linewidth=0)
    ax.text(19.5, 0.03, "plug-in window\n18-22h", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=TEXT_2)
    for series, color, label in ((winter, BLUE, "Winter (Nov-Feb)"), (summer, AQUA, "Summer (May-Aug)")):
        if len(series):
            prof = series.groupby(series.index.hour).mean()
            ax.plot(prof.index, prof.values, color=color, linewidth=2, marker="o", markersize=4, label=label)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (Vienna time)")
    ax.set_ylabel("EUR/MWh")
    ax.set_title("Average day-ahead price by hour, last 12 months")
    subtitle(ax, "Evenings are expensive, nights (and sunny middays) are cheap")
    ax.legend(loc="upper left")
    save(fig, paths.figures / "02_hourly_price_profile.png")

    # 3) KPI by weekday in winter (Nov-Feb, last 3 winters) - the season we forecast
    winter_kpi = kpi.dropna()
    winter_kpi = winter_kpi[
        (winter_kpi.index >= winter_kpi.index.max() - pd.Timedelta(days=3 * 365))
        & np.isin(winter_kpi.index.month, [11, 12, 1, 2])
    ]
    eff = effective_weekday(winter_kpi.index)
    groups = [winter_kpi.to_numpy()[eff == w] for w in range(7)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bp = ax.boxplot(groups, tick_labels=WEEKDAYS, showfliers=False, patch_artist=True, widths=0.5)
    for patch in bp["boxes"]:
        patch.set(facecolor=BLUE, alpha=0.25, edgecolor=BLUE)
    for med in bp["medians"]:
        med.set(color=BLUE, linewidth=2)
    for part in bp["whiskers"] + bp["caps"]:
        part.set(color=TEXT_2, linewidth=1)
    ax.set_ylabel("EUR/MWh")
    ax.set_title("Spread by weekday in winter (Nov-Feb, last 3 winters)")
    subtitle(ax, "Public holidays are grouped with Sundays; whiskers = typical range")
    save(fig, paths.figures / "03_kpi_by_weekday.png")
    stats["median_by_weekday_winter"] = {WEEKDAYS[w]: float(np.median(g)) for w, g in enumerate(groups) if len(g)}

    # 4) January average per year --------------------------------------
    jan = kpi[kpi.index.month == 1].dropna()
    jan_mean = jan.groupby(jan.index.year).mean()
    if len(jan_mean):
        fig, ax = plt.subplots(figsize=(9, 4))
        xpos = np.arange(len(jan_mean))
        ax.bar(xpos, jan_mean.values, color=BLUE, width=0.6)
        ax.set_xticks(xpos, [str(y) for y in jan_mean.index])
        for x, v in zip(xpos, jan_mean.values):
            ax.text(x, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=TEXT_2)
        ax.set_ylabel("EUR/MWh")
        ax.set_title("Average January spread per year")
        subtitle(ax, "How much smart charging was worth in each past January")
        save(fig, paths.figures / "04_january_by_year.png")
    stats["january_mean_by_year"] = {int(k): float(v) for k, v in jan_mean.items()}

    # 5) Heatmap hour x month (last 3 years) ----------------------------
    last3 = hourly[hourly.index >= hourly.index.max() - pd.Timedelta(days=3 * 365)]
    pivot = last3.groupby([last3.index.month, last3.index.hour]).mean().unstack(level=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", origin="lower")
    ax.set_xticks(range(pivot.shape[1]))
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticklabels([month_names[m - 1] for m in pivot.columns])
    ax.set_yticks(range(0, 24, 3))
    ax.set_ylabel("Hour of day")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Average price, EUR/MWh", color=TEXT_2)
    ax.set_title("When is electricity expensive? (last 3 years)")
    subtitle(ax, "Darker = more expensive")
    save(fig, paths.figures / "05_price_heatmap_hour_month.png")

    valid = kpi.dropna()
    stats.update(
        {
            "kpi_mean_all": float(valid.mean()),
            "kpi_median_all": float(valid.median()),
            "kpi_mean_last_365d": float(valid[valid.index >= valid.index.max() - pd.Timedelta(days=365)].mean()),
            "kpi_mean_last_28d": float(valid.iloc[-28:].mean()),
            "kpi_min": float(valid.min()),
            "kpi_max": float(valid.max()),
            "kpi_max_date": str(valid.idxmax().date()),
            "savings_eur_per_charge_mean_last_365d": float(
                valid[valid.index >= valid.index.max() - pd.Timedelta(days=365)].mean() / 1000 * config.KWH_PER_CHARGE
            ),
        }
    )
    log.info("Created exploration figures in %s", paths.figures)
    return stats
