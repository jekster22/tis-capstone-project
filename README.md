# ChargeWise - How much is smart EV charging worth tomorrow?

**Time Series Analysis - Capstone Project · FH Oberösterreich, Hagenberg · Winter term 2026/27**

Most EV owners plug in after work and charge immediately - exactly when electricity is most
expensive. Smart wallboxes (e.g. from KEBA) on dynamic tariffs can shift charging to the
cheapest hours of the day instead. **We forecast how much this is worth on every day of
January 2027.**

| | |
|---|---|
| **Dataset** | ENTSO-E Transparency Platform - day-ahead prices, bidding zone Austria (AT), EUR/MWh, available since Oct 2018 (Austria's own price zone), updated daily |
| **KPI** | *Smart-charging spread* (EUR/MWh) = mean price 18:00-22:00 minus mean of the 4 cheapest hours of the same day (Europe/Vienna) |
| **Forecast** | one value per day, 1-31 January 2027 → [`predictions/predictions.parquet`](predictions/) |
| **Business value** | spread / 1000 × 44 kWh = EUR saved per charge by charging smart |

## Team

| Member | Main responsibility |
|---|---|
| Doris Dulic | Business understanding, presentation |
| Javid Huseynzade | Data acquisition & pipeline engineering |
| Luka Vujicic | Data preparation, KPI & exploratory analysis |
| Mohammad Raiyaan Zakaria | Modelling & evaluation |

## Repository structure (follows the Data Science Process / CRISP-DM)

```
chargewise/
├── docs/
│   ├── 01_business_understanding.md   1. Business understanding
│   ├── 02_kpi_definition.md           KPI definition + how to verify it
│   └── 03_modelling_approach.md       models, backtesting, metrics
├── chargewise/                        the Python package
│   ├── config.py                      all settings: KPI, time zone, forecast window
│   ├── data_acquisition.py            2a. download & store prices (ENTSO-E / Energy-Charts)
│   ├── data_preparation.py            2b. cleaning, 15-min → hourly, daily KPI
│   ├── exploration.py                 2c. exploratory analysis & figures
│   ├── features.py                    3.  features for the ML models
│   ├── models.py                      3.  8 forecasting models (baselines → ML)
│   ├── evaluation.py                  4.  time-series backtesting & model selection
│   ├── diagnostics.py                 4b. accuracy checks: error by horizon, perfect-knowledge ceiling, interval coverage
│   ├── deployment.py                  5.  final January 2027 forecast + live check
│   ├── reporting.py                   results summary for the presentation
│   ├── plotting.py                    shared chart style
│   └── synthetic.py                   synthetic prices for offline testing only
├── data/
│   ├── raw/                           downloaded prices (re-created by the pipeline, not committed)
│   └── processed/                     daily_kpi.parquet
├── reports/
│   ├── figures/                       all charts (01-10)
│   ├── accuracy_diagnostics.json      how accurate is the model, and how accurate could it get?
│   ├── backtest_summary.csv           model comparison
│   └── results_summary.md             every number for the presentation
├── predictions/
│   ├── predictions.parquet            ← the file we submit (31 rows)
│   └── predictions_detailed.csv       with 80 % intervals and EUR per charge
├── tests/                             pytest: KPI, features, models, download code, full pipeline
├── main.py                            runs everything
└── requirements.txt
```

## Quick start

**1. Install** (Python 3.10-3.13)

```bash
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. (Recommended) ENTSO-E API token** - free:
register at <https://transparency.entsoe.eu>, request RESTful API access (see ENTSO-E's API
guide; access is granted by e-mail), then generate a token under *My Account Settings*.
Copy `.env.example` to `.env` and paste the token:

```
ENTSOE_API_KEY=your-token-here
```

Without a token the pipeline automatically uses the
[Energy-Charts API](https://api.energy-charts.info) (Fraunhofer ISE), which republishes the same
day-ahead auction prices and needs no key. Its free tier allows ~2 requests/minute, so the first
download takes ~5 minutes; later runs use the cache.

**3. Run the whole pipeline**

```bash
python main.py
```

This downloads the data, computes the KPI, makes the figures, backtests 8 models (~2-3 min),
picks the best one, and writes `predictions/predictions.parquet` plus
`reports/results_summary.md`.

Useful options:

```bash
python main.py --skip-download          # reuse downloaded data
python main.py --fast                   # fewer backtest folds, ~30 s
python main.py --steps evaluate,forecast,report
python main.py --model ensemble         # force a specific model
python main.py --source entsoe          # force the official ENTSO-E API
python main.py --demo                   # offline test with SYNTHETIC data → demo_output/
pytest                                  # run the tests (no internet needed)
```

## Timeline & submission checklist

- [ ] **30 or 31 Dec 2026** - run `python main.py` (gets all prices up to 31 Dec)
- [ ] check `reports/results_summary.md` and `reports/figures/07_forecast_january_2027.png`
- [ ] commit `predictions/predictions.parquet` and submit it **before 1 Jan 2027**
- [ ] **after 1 Jan** - re-run `python main.py`: the submitted file is protected (a re-run writes
      `predictions_rerun.parquet`), and `reports/figures/08_january_2027_forecast_vs_actual.png`
      compares our forecast with reality so far → great for the presentation on 22 Jan
- [ ] 21 Jan 2027 - submit repo link + presentation

The final model never uses data after 31 Dec 2026 (`DATA_CUTOFF` in `config.py`), even when
re-run in January, so results are reproducible.

## Method in one paragraph

Hourly (since Oct 2025: 15-minute) Austrian day-ahead prices are averaged to hours in
Vienna time and turned into one KPI value per day. We compare naive baselines, Holt-Winters,
SARIMA, a robust Huber regression, gradient boosting and an ensemble. The ML models are
*direct multi-horizon* models: they learn "the KPI h days after today" from calendar features
(weekday, holidays, season) and the recent KPI level, with everything scaled by the last
28 days' level so patterns transfer between calm years and the 2022 energy crisis. All models
are evaluated by **backtesting**: we pretend it is 31 Dec 2019 … 2025 and forecast the
following January, plus the last 24 months one month at a time. The model with the lowest
error relative to the "same weekday last week" baseline (half all folds, half past Januaries)
is used for January 2027. Details:
[`docs/03_modelling_approach.md`](docs/03_modelling_approach.md).

## Results

See [`reports/results_summary.md`](reports/results_summary.md) (generated by `main.py`) and
[`reports/figures/`](reports/figures/).

## Troubleshooting

| Problem | Fix |
|---|---|
| `No ENTSOE_API_KEY found` | fine - Energy-Charts is used automatically; for the official source add the token to `.env` |
| Energy-Charts download is slow | its free tier allows ~2 requests/minute; the pipeline waits automatically, later runs use the cache |
| A download fails | run again (cached years are kept), or switch source: `--source entsoe` / `--source energy-charts` |
| No internet at all | `python main.py --demo` tests everything on synthetic data (results are not real) |
| Want to use your own export | `--source csv --csv-path file.csv` with columns `timestamp_utc,price_eur_mwh` |

## Data sources & attribution

- ENTSO-E Transparency Platform, Day-ahead Prices, bidding zone AT - <https://transparency.entsoe.eu>
- Energy-Charts.info, Fraunhofer ISE - <https://energy-charts.info> (fallback source)

Raw price data is not committed; `python main.py` downloads it again.
