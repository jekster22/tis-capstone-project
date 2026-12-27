"""Step 4b - Accuracy diagnostics: how good is the chosen model, and how good *could* it be?

Uses only the backtest predictions (``reports/backtest_predictions.parquet``):

1. Error by forecast horizon   - does the error grow from day 1 to day 31?
2. Perfect-knowledge ceiling   - what if we had known each month's true average in advance?
                                 The gap between our error and this "oracle" is the most any
                                 better level forecast (gas prices, futures, ...) could gain.
3. Interval coverage           - do the 80 % intervals contain the real value ~80 % of the time?
                                 Computed out-of-sample (leave-one-fold-out), so it is honest.
4. Monthly level               - how far off was the predicted monthly average in each January?

Outputs: ``reports/accuracy_diagnostics.json`` and figures 09 + 10.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import config
from .config import Paths
from .plotting import BLUE, ORANGE, TEXT_2, apply_style, plt, save, subtitle

log = logging.getLogger(__name__)
HORIZON_BINS = [0, 7, 14, 21, 31]
HORIZON_LABELS = ["days 1-7", "days 8-14", "days 15-21", "days 22-31"]


def _fold_mae(df: pd.DataFrame, pred_col: str = "prediction") -> float:
    """Mean over folds of the per-fold MAE (every forecast situation counts equally)."""
    per_fold = (df[pred_col] - df["actual"]).abs().groupby(df["fold"]).mean()
    return float(per_fold.mean())


def error_by_horizon(bt: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for name in (model, config.BASELINE_MODEL):
        d = bt[bt["model"] == name]
        bucket = pd.cut(d["horizon"], HORIZON_BINS, labels=HORIZON_LABELS)
        mae = (d["prediction"] - d["actual"]).abs().groupby(bucket, observed=True).mean()
        rows.append(mae.rename(name))
    return pd.concat(rows, axis=1)


def perfect_knowledge(bt: pd.DataFrame, model: str) -> pd.DataFrame:
    """Compare our error with 'oracle' forecasts that know each month's true average."""
    d = bt[bt["model"] == model].copy()
    base = bt[bt["model"] == config.BASELINE_MODEL].copy()
    true_mean = d.groupby("fold")["actual"].transform("mean")
    d["oracle_flat"] = true_mean
    d["oracle_pattern"] = d["prediction"] * true_mean / d.groupby("fold")["prediction"].transform("mean")
    out = {}
    for scope, mask_d, mask_b in (
        ("january", d["kind"] == "january", base["kind"] == "january"),
        ("all", d["kind"].notna(), base["kind"].notna()),
    ):
        if not mask_d.any():
            continue
        x = d[mask_d]
        out[scope] = {
            "baseline": _fold_mae(base[mask_b]),
            "our_model": _fold_mae(x),
            "perfect_level_our_pattern": _fold_mae(x, "oracle_pattern"),
            "perfect_level_flat": _fold_mae(x, "oracle_flat"),
        }
    return pd.DataFrame(out)


def interval_coverage(bt: pd.DataFrame, model: str) -> dict:
    """Out-of-sample coverage: interval quantiles come from all *other* folds."""
    d = bt[bt["model"] == model].copy()
    d["rel_err"] = (d["actual"] - d["prediction"]) / d["level_at_origin"]
    lo_q, hi_q = config.INTERVAL_QUANTILES
    inside = []
    for fold, g in d.groupby("fold"):
        others = d.loc[d["fold"] != fold, "rel_err"]
        lo, hi = others.quantile(lo_q), others.quantile(hi_q)
        inside.append(pd.DataFrame({"kind": g["kind"], "inside": g["rel_err"].between(lo, hi)}))
    inside = pd.concat(inside)
    return {
        "target": float(hi_q - lo_q),
        "all": float(inside["inside"].mean()),
        "january": float(inside.loc[inside["kind"] == "january", "inside"].mean()) if (inside["kind"] == "january").any() else None,
    }


def monthly_level_errors(bt: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for name in (model, config.BASELINE_MODEL):
        d = bt[(bt["model"] == name) & (bt["kind"] == "january")]
        g = d.groupby("fold").agg(actual=("actual", "mean"), predicted=("prediction", "mean"))
        g["error_pct"] = (g["predicted"] - g["actual"]) / g["actual"] * 100
        g["model"] = name
        rows.append(g.reset_index())
    return pd.concat(rows, ignore_index=True)


def run(paths: Paths, model: str, backtest_predictions: pd.DataFrame | None = None) -> dict:
    bt = backtest_predictions if backtest_predictions is not None else pd.read_parquet(paths.backtest_predictions)
    bt = bt.dropna(subset=["actual"])
    by_h = error_by_horizon(bt, model)
    ceiling = perfect_knowledge(bt, model)
    coverage = interval_coverage(bt, model)
    monthly = monthly_level_errors(bt, model)

    ours = monthly[monthly["model"] == model]
    base = monthly[monthly["model"] == config.BASELINE_MODEL]
    result = {
        "model": model,
        "mae_by_horizon": {k: {h: round(v, 2) for h, v in by_h[k].items()} for k in by_h.columns},
        "perfect_knowledge": {s: {k: round(v, 2) for k, v in ceiling[s].items()} for s in ceiling.columns},
        "interval_coverage": coverage,
        "january_monthly_level": {
            r["fold"]: {"actual": round(r["actual"], 1), "predicted": round(r["predicted"], 1), "error_pct": round(r["error_pct"], 1)}
            for _, r in ours.iterrows()
        },
        "january_monthly_level_abs_error_pct": {
            "our_model": float(ours["error_pct"].abs().mean()) if len(ours) else None,
            "baseline": float(base["error_pct"].abs().mean()) if len(base) else None,
        },
    }
    for scope, vals in result["perfect_knowledge"].items():
        # share of our remaining error that a perfect monthly level could remove at most
        vals["max_gain_from_perfect_level_pct"] = round(
            (1 - min(vals["perfect_level_our_pattern"], vals["perfect_level_flat"]) / vals["our_model"]) * 100, 1
        )
    (paths.reports / "accuracy_diagnostics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _plot_horizon(paths, by_h, model)
    _plot_ceiling(paths, ceiling, model)
    log.info("Wrote accuracy diagnostics (figures 09, 10 and reports/accuracy_diagnostics.json)")
    return result


def _plot_horizon(paths: Paths, by_h: pd.DataFrame, model: str) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(by_h))
    for name, color in ((config.BASELINE_MODEL, BLUE), (model, ORANGE)):
        ax.plot(x, by_h[name].to_numpy(), color=color, linewidth=2, marker="o", markersize=7)
        ax.text(x[-1] + 0.08, by_h[name].iloc[-1], f"  {name}", color=TEXT_2, fontsize=9, va="center")
        for xi, v in zip(x, by_h[name].to_numpy()):
            ax.text(xi, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT_2)
    ax.set_xticks(x, list(by_h.index))
    ax.set_xlim(-0.3, len(x) - 1 + 1.3)
    ax.set_ylim(0, max(by_h.max()) * 1.2)
    ax.set_ylabel("Mean absolute error, EUR/MWh")
    ax.set_title("How far ahead can we forecast?")
    subtitle(ax, "Error hardly grows with the horizon: beyond the weekly pattern, no day-specific information exists")
    save(fig, paths.figures / "09_accuracy_by_horizon.png")


def _plot_ceiling(paths: Paths, ceiling: pd.DataFrame, model: str) -> None:
    apply_style()
    labels = {
        "baseline": "Baseline: same weekday last week",
        "our_model": f"Our model ({model})",
        "perfect_level_our_pattern": "Perfect monthly average + our weekday pattern",
        "perfect_level_flat": "Perfect monthly average, same every day",
    }
    scopes = [s for s in ("january", "all") if s in ceiling.columns]
    fig, axes = plt.subplots(1, len(scopes), figsize=(12, 3.9), sharey=True)
    fig.subplots_adjust(left=0.27, right=0.97, wspace=0.12)
    axes = np.atleast_1d(axes)
    order = ["baseline", "our_model", "perfect_level_our_pattern", "perfect_level_flat"]
    for ax, scope in zip(axes, scopes):
        vals = ceiling[scope].reindex(order)
        colors = [ORANGE if k == "our_model" else BLUE for k in order]
        alphas = [1.0, 1.0, 0.45, 0.45]
        y = np.arange(len(order))[::-1]
        for yi, v, c, a in zip(y, vals.to_numpy(), colors, alphas):
            ax.barh(yi, v, color=c, alpha=a, height=0.6)
            ax.text(v, yi, f" {v:.1f}", va="center", fontsize=9, color=TEXT_2)
        ax.set_yticks(y, [labels[k] for k in order])
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, vals.max() * 1.2)
        ax.set_xlabel("Mean absolute error, EUR/MWh")
        ax.set_title("Past Januaries" if scope == "january" else "All 31 test months", fontsize=11, pad=8)
    fig.suptitle("How good could it get? Our error vs. a forecast with perfect knowledge", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color="#191919", y=1.04)
    fig.text(0.01, 0.955, "Light bars know each month's true average in advance - impossible in reality. "
             "The small gap shows most remaining error is day-to-day weather noise.",
             fontsize=9, color=TEXT_2, ha="left")
    save(fig, paths.figures / "10_accuracy_ceiling.png")
