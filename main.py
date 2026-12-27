"""ChargeWise - run the whole data science pipeline with one command.

    python main.py                      # real data (ENTSO-E if a key is set, else Energy-Charts)
    python main.py --source entsoe      # force the official ENTSO-E API (needs ENTSOE_API_KEY)
    python main.py --skip-download      # reuse data/raw from the last run
    python main.py --fast               # fewer backtest folds (quick check, ~1 min)
    python main.py --demo               # synthetic data, offline test, writes to demo_output/
    python main.py --steps evaluate,forecast,report

Steps (Data Science Process):
    acquire  -> data/raw/                 2a  data acquisition & storage
    prepare  -> data/processed/           2b  cleaning, hourly prices, daily KPI
    explore  -> reports/figures/01-05     2c  exploratory analysis
    evaluate -> reports/backtest_*        3/4 modelling & evaluation (backtest)
    forecast -> predictions/              5   deployment: January 2027 forecast
    report   -> reports/results_summary.md, accuracy diagnostics (figures 09-10)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import pandas as pd

from chargewise import config
from chargewise.config import get_paths

ALL_STEPS = ["acquire", "prepare", "explore", "evaluate", "forecast", "report"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ChargeWise forecasting pipeline")
    p.add_argument("--source", default="auto", choices=["auto", "entsoe", "energy-charts", "csv"],
                   help="where to download prices from (default: auto)")
    p.add_argument("--csv-path", default=None, help="CSV with columns timestamp_utc,price_eur_mwh (for --source csv)")
    p.add_argument("--steps", default=",".join(ALL_STEPS), help=f"comma-separated subset of {ALL_STEPS}")
    p.add_argument("--skip-download", action="store_true", help="use the raw data from the last run")
    p.add_argument("--fast", action="store_true", help="fewer backtest folds for a quick run")
    p.add_argument("--model", default=None, help="force a model for the final forecast (default: best in backtest)")
    p.add_argument("--demo", action="store_true", help="use synthetic data (offline test), outputs in demo_output/")
    p.add_argument("--overwrite-predictions", action="store_true",
                   help="allow overwriting predictions.parquet after the submission deadline")
    return p.parse_args(argv)


def run(argv=None, root=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("matplotlib", "PIL", "urllib3", "entsoe"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger("chargewise")
    paths = get_paths(demo=args.demo, root=root)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        raise SystemExit(f"Unknown step(s): {sorted(unknown)}")
    if args.skip_download and "acquire" in steps:
        steps.remove("acquire")
    if args.demo:
        log.warning("DEMO MODE: synthetic prices, results are NOT real. Output folder: %s", paths.root)

    from chargewise import (
        data_acquisition, data_preparation, deployment, diagnostics, evaluation, exploration, reporting,
    )

    t_start = time.time()
    data_report_file = paths.reports / "data_quality.json"
    eda_file = paths.reports / "eda_stats.json"

    # 2a acquire -------------------------------------------------------------
    if "acquire" in steps:
        log.info("=== Step 2a: data acquisition ===")
        source = "synthetic" if args.demo else args.source
        prices = data_acquisition.download_prices(paths, source=source, csv_path=args.csv_path)
    else:
        prices = None

    # 2b prepare -------------------------------------------------------------
    if "prepare" in steps:
        log.info("=== Step 2b: data preparation & KPI ===")
        if prices is None:
            prices = data_acquisition.load_raw_prices(paths)
        hourly, daily, data_report = data_preparation.prepare(paths, prices)
        data_report_file.write_text(json.dumps(data_report, indent=2), encoding="utf-8")
    daily = data_preparation.load_daily_kpi(paths)
    data_report = json.loads(data_report_file.read_text(encoding="utf-8")) if data_report_file.exists() else {}

    # 2c explore -------------------------------------------------------------
    if "explore" in steps:
        log.info("=== Step 2c: exploratory analysis ===")
        hourly = data_preparation.load_hourly(paths)
        eda_stats = exploration.explore(paths, hourly, daily)
        eda_file.write_text(json.dumps(eda_stats, indent=2), encoding="utf-8")
    eda_stats = json.loads(eda_file.read_text(encoding="utf-8")) if eda_file.exists() else {}

    y = deployment.training_series(daily)

    # 3/4 model & evaluate -----------------------------------------------------
    if "evaluate" in steps:
        log.info("=== Steps 3-4: modelling & backtest evaluation ===")
        summary = evaluation.evaluate(paths, y, fast=args.fast)
    elif paths.backtest_summary.exists():
        summary = pd.read_csv(paths.backtest_summary)
    else:
        summary = None

    best = args.model or (evaluation.best_model_name(summary) if summary is not None else "ensemble")
    backtest_predictions = pd.read_parquet(paths.backtest_predictions) if paths.backtest_predictions.exists() else None

    # 5 deploy -----------------------------------------------------------------
    forecast = None
    if "forecast" in steps:
        log.info("=== Step 5: final forecast for January 2027 (model: %s) ===", best)
        forecast = deployment.make_forecast(
            paths, daily, best, backtest_predictions=backtest_predictions, overwrite=args.overwrite_predictions
        )
    elif paths.predictions_detailed.exists():
        forecast = pd.read_csv(paths.predictions_detailed)

    # report -------------------------------------------------------------------
    if "report" in steps:
        log.info("=== Report ===")
        if summary is None or forecast is None or not eda_stats:
            log.warning("Report needs the explore, evaluate and forecast outputs - skipping.")
        else:
            reporting.plot_backtest(paths, summary, backtest_predictions, best)
            diag = diagnostics.run(paths, best, backtest_predictions)
            live = deployment.live_check(paths, daily)
            reporting.write_summary(paths, data_report, eda_stats, summary, best, forecast, live, args.demo, diag)

    if "forecast" in steps:
        log.info("Done in %.0f s. Submission file: %s", time.time() - t_start, paths.submission)
    else:
        log.info("Done in %.0f s.", time.time() - t_start)
    return 0


if __name__ == "__main__":
    sys.exit(run())
