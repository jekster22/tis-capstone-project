"""Shared, consistent chart style for all figures (static PNGs, light mode)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (fixed order, never cycled)
BLUE = "#257de0"     # series 1 - actual / main series
ORANGE = "#f47230"   # series 2 - forecast / highlight
AQUA = "#00b894"     # series 3
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BAND = "#257de0"     # used with low alpha for intervals / windows


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 20,
            "axes.axisbelow": True,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def subtitle(ax, text: str) -> None:
    """Small grey line under the title (explains what the chart shows)."""
    ax.text(0, 1.015, text, transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom", ha="left")


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
