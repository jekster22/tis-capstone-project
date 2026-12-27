# ChargeWise - results summary

_Generated 2026-12-18 15:32 (Vienna time)._

## 1. Data

- Source: Energy-Charts.info (Fraunhofer ISE), CC BY 4.0
- Bidding zone: AT, unit EUR/MWh
- Days covered: 2018-10-01 -> 2026-12-19 (3002 days, 3002 with a valid KPI)
- Raw price values: 104,092; negative prices: 2,054; price range -500.0 to 1965.9 EUR/MWh

## 2. The KPI in numbers

- Average spread, all history: **64.6 EUR/MWh** (median 47.4)
- Average spread, last 365 days: **109.7 EUR/MWh** = about **4.83 EUR saved per 44 kWh charge**
- Average spread, last 28 days: 99.9 EUR/MWh
- Highest spread: 505.0 EUR/MWh on 2026-05-01
- Average January spread per year: 2019: 20.8, 2020: 12.8, 2021: 21.0, 2022: 73.2, 2023: 61.2, 2024: 33.5, 2025: 53.4, 2026: 54.3
- Median spread by weekday in winter (Nov-Feb, last 3 winters): Mon: 64.5, Tue: 47.7, Wed: 48.4, Thu: 47.1, Fri: 41.2, Sat: 34.9, Sun/Hol: 35.6

## 3. Model comparison (backtest)

relMAE = error divided by the error of the 'same weekday last week' baseline in the same period (geometric mean over folds). Below 1 = better than the baseline. Selection score = 0.5 x relMAE(all) + 0.5 x relMAE(Jan); lowest wins.

| Rank | Model | Selection score | relMAE (all) | relMAE (Jan) | MAE all (EUR/MWh) | MAE Jan (EUR/MWh) | Bias | Share of folds beating baseline |
|---|---|---|---|---|---|---|---|---|
| 1 | ensemble | 0.74 | 0.78 | 0.71 | 33.27 | 16.26 | -8.52 | 0.97 |
| 2 | sarima | 0.77 | 0.83 | 0.71 | 36.02 | 16.20 | -14.69 | 0.77 |
| 3 | gbm_direct | 0.77 | 0.77 | 0.78 | 32.33 | 18.24 | -6.33 | 0.84 |
| 4 | holt_winters | 0.78 | 0.81 | 0.74 | 35.55 | 17.37 | -4.54 | 0.94 |
| 5 | huber_direct | 0.84 | 0.83 | 0.85 | 35.68 | 20.97 | -2.30 | 0.81 |
| 6 | weekday_profile_4w | 0.96 | 0.90 | 1.02 | 37.95 | 26.68 | 3.66 | 0.68 |
| 7 | seasonal_naive_7 | 1.00 | 1.00 | 1.00 | 42.85 | 22.79 | 0.15 | 0.00 |
| 8 | naive_last | 1.01 | 0.93 | 1.09 | 42.40 | 26.30 | -6.96 | 0.58 |

Model descriptions:

- `naive_last`: Every future day equals the last observed day
- `seasonal_naive_7`: Same weekday of the last observed week
- `weekday_profile_4w`: Mean of the same weekday over the last 4 weeks (holidays treated as Sundays)
- `holt_winters`: Exponential smoothing, damped trend + weekly seasonality, on log scale
- `sarima`: SARIMA(1,0,1)(1,0,1)[7] with constant, on log scale
- `huber_direct`: Robust (Huber) linear regression on calendar + recent-level features
- `gbm_direct`: Gradient boosting (absolute-error loss) on calendar + recent-level features
- `ensemble`: Average of gbm_direct, holt_winters and sarima (ML and statistical models make different errors)

**Chosen model: `ensemble`** - error 22 % lower than the seasonal naive baseline over all folds (average MAE 33.3 vs 42.8 EUR/MWh).

## 4. Forecast for January 2027

- Average predicted spread: **58.2 EUR/MWh** = **2.56 EUR saved per 44 kWh charge** (before VAT)
- Best day for smart charging: 2027-01-25 (81.5 EUR/MWh)
- Smallest benefit: 2027-01-09 (46.8 EUR/MWh)

| date | weekday | prediction_eur_per_mwh | lower_80_eur_per_mwh | upper_80_eur_per_mwh | savings_eur_per_charge |
|---|---|---|---|---|---|
| 2027-01-01 | Friday | 47.93 | 4.72 | 129.85 | 2.11 |
| 2027-01-02 | Saturday | 47.97 | 4.76 | 129.90 | 2.11 |
| 2027-01-03 | Sunday | 49.09 | 5.88 | 131.02 | 2.16 |
| 2027-01-04 | Monday | 78.32 | 35.11 | 160.24 | 3.45 |
| 2027-01-05 | Tuesday | 51.53 | 8.32 | 133.45 | 2.27 |
| 2027-01-06 | Wednesday | 55.63 | 12.42 | 137.55 | 2.45 |
| 2027-01-07 | Thursday | 68.15 | 24.94 | 150.07 | 3.00 |
| 2027-01-08 | Friday | 55.17 | 11.96 | 137.10 | 2.43 |
| 2027-01-09 | Saturday | 46.82 | 3.61 | 128.74 | 2.06 |
| 2027-01-10 | Sunday | 54.49 | 11.28 | 136.41 | 2.40 |
| 2027-01-11 | Monday | 80.86 | 37.65 | 162.79 | 3.56 |
| 2027-01-12 | Tuesday | 51.69 | 8.48 | 133.61 | 2.27 |
| 2027-01-13 | Wednesday | 59.43 | 16.22 | 141.35 | 2.61 |
| 2027-01-14 | Thursday | 67.60 | 24.40 | 149.53 | 2.97 |
| 2027-01-15 | Friday | 53.43 | 10.22 | 135.35 | 2.35 |
| 2027-01-16 | Saturday | 46.96 | 3.75 | 128.88 | 2.07 |
| 2027-01-17 | Sunday | 53.65 | 10.44 | 135.58 | 2.36 |
| 2027-01-18 | Monday | 81.35 | 38.14 | 163.27 | 3.58 |
| 2027-01-19 | Tuesday | 52.00 | 8.79 | 133.93 | 2.29 |
| 2027-01-20 | Wednesday | 59.97 | 16.76 | 141.89 | 2.64 |
| 2027-01-21 | Thursday | 66.55 | 23.34 | 148.47 | 2.93 |
| 2027-01-22 | Friday | 54.92 | 11.71 | 136.84 | 2.42 |
| 2027-01-23 | Saturday | 47.54 | 4.33 | 129.46 | 2.09 |
| 2027-01-24 | Sunday | 54.38 | 11.17 | 136.31 | 2.39 |
| 2027-01-25 | Monday | 81.47 | 38.27 | 163.40 | 3.58 |
| 2027-01-26 | Tuesday | 52.68 | 9.47 | 134.60 | 2.32 |
| 2027-01-27 | Wednesday | 60.19 | 16.98 | 142.11 | 2.65 |
| 2027-01-28 | Thursday | 66.66 | 23.45 | 148.58 | 2.93 |
| 2027-01-29 | Friday | 53.94 | 10.74 | 135.87 | 2.37 |
| 2027-01-30 | Saturday | 48.53 | 5.33 | 130.46 | 2.14 |
| 2027-01-31 | Sunday | 54.96 | 11.75 | 136.88 | 2.42 |

## 5. Accuracy diagnostics

**Error by forecast horizon** (MAE, EUR/MWh, all folds) - figure 09:

| Horizon | ensemble | seasonal_naive_7 |
|---|---|---|
| days 1-7 | 30.70 | 41.13 |
| days 8-14 | 35.95 | 43.64 |
| days 15-21 | 31.77 | 41.97 |
| days 22-31 | 34.47 | 44.65 |

**How good could it get?** Forecasts that know each month's true average in advance (impossible in reality) - figure 10:

| Forecast | MAE past Januaries | MAE all folds |
|---|---|---|
| Baseline (same weekday last week) | 22.79 | 42.85 |
| Our model (ensemble) | 16.26 | 33.27 |
| Perfect monthly average + our pattern | 15.31 | 27.78 |
| Perfect monthly average, flat | 16.27 | 27.68 |

- Even a perfect monthly level would reduce our error by at most 6 % (past Januaries), 17 % (all folds). The rest is day-to-day noise (wind, cold snaps) that cannot be known weeks ahead.
- 80 % prediction interval, out-of-sample coverage: 79 % of days overall, 86 % in past Januaries (target 80 %).
- Monthly average in past Januaries off by 19 % on average (baseline 23 %): Jan 2020: +35 %, Jan 2021: -7 %, Jan 2022: +16 %, Jan 2023: -4 %, Jan 2024: -10 %, Jan 2025: -20 %, Jan 2026: -41 %

## Figures

- `reports/figures/01_kpi_over_time.png`
- `reports/figures/02_hourly_price_profile.png`
- `reports/figures/03_kpi_by_weekday.png`
- `reports/figures/04_january_by_year.png`
- `reports/figures/05_price_heatmap_hour_month.png`
- `reports/figures/06_backtest_model_comparison.png`
- `reports/figures/06b_backtest_last_january.png`
- `reports/figures/07_forecast_january_2027.png`
- `reports/figures/07b_january_2027_savings_calendar.png`
- `reports/figures/09_accuracy_by_horizon.png`
- `reports/figures/10_accuracy_ceiling.png`
