# ChargeWise - results summary

_Generated 2026-12-31 13:57 (Vienna time)._

## 1. Data

- Source: ENTSO-E Transparency Platform, https://transparency.entsoe.eu
- Bidding zone: AT, unit EUR/MWh
- Days covered: 2018-10-01 -> 2027-01-01 (3015 days, 3014 with a valid KPI)
- Raw price values: 105,244; negative prices: 2,043; price range -500.0 to 1001.0 EUR/MWh

## 2. The KPI in numbers

- Average spread, all history: **64.5 EUR/MWh** (median 47.3)
- Average spread, last 365 days: **110.5 EUR/MWh** = about **4.86 EUR saved per 44 kWh charge**
- Average spread, last 28 days: 68.9 EUR/MWh
- Highest spread: 505.0 EUR/MWh on 2026-05-01
- Average January spread per year: 2019: 20.8, 2020: 12.8, 2021: 21.0, 2022: 73.2, 2023: 61.2, 2024: 33.5, 2025: 53.4, 2026: 54.3, 2027: 81.2
- Median spread by weekday in winter (Nov-Feb, last 3 winters): Mon: 62.8, Tue: 48.2, Wed: 50.2, Thu: 46.2, Fri: 40.7, Sat: 33.8, Sun/Hol: 37.4

## 3. Model comparison (backtest)

relMAE = error divided by the error of the 'same weekday last week' baseline in the same period (geometric mean over folds). Below 1 = better than the baseline. Selection score = 0.5 x relMAE(all) + 0.5 x relMAE(Jan); lowest wins.

| Rank | Model | Selection score | relMAE (all) | relMAE (Jan) | MAE all (EUR/MWh) | MAE Jan (EUR/MWh) | Bias | Share of folds beating baseline |
|---|---|---|---|---|---|---|---|---|
| 1 | ensemble | 0.75 | 0.78 | 0.71 | 34.07 | 16.19 | -8.08 | 0.97 |
| 2 | sarima | 0.77 | 0.83 | 0.71 | 36.21 | 16.31 | -13.45 | 0.77 |
| 3 | holt_winters | 0.77 | 0.81 | 0.74 | 36.09 | 17.18 | -4.96 | 0.90 |
| 4 | gbm_direct | 0.78 | 0.78 | 0.78 | 33.12 | 18.21 | -5.83 | 0.81 |
| 5 | huber_direct | 0.84 | 0.84 | 0.85 | 36.41 | 20.98 | -2.29 | 0.81 |
| 6 | weekday_profile_4w | 0.96 | 0.90 | 1.02 | 38.45 | 26.68 | 3.15 | 0.68 |
| 7 | seasonal_naive_7 | 1.00 | 1.00 | 1.00 | 43.39 | 22.79 | 0.19 | 0.00 |
| 8 | naive_last | 1.02 | 0.94 | 1.09 | 43.46 | 26.30 | -6.53 | 0.55 |

Model descriptions:

- `naive_last`: Every future day equals the last observed day
- `seasonal_naive_7`: Same weekday of the last observed week
- `weekday_profile_4w`: Mean of the same weekday over the last 4 weeks (holidays treated as Sundays)
- `holt_winters`: Exponential smoothing, damped trend + weekly seasonality, on log scale
- `sarima`: SARIMA(1,0,1)(1,0,1)[7] with constant, on log scale
- `huber_direct`: Robust (Huber) linear regression on calendar + recent-level features
- `gbm_direct`: Gradient boosting (absolute-error loss) on calendar + recent-level features
- `ensemble`: Average of gbm_direct, holt_winters and sarima (ML and statistical models make different errors)

**Chosen model: `ensemble`** - error 22 % lower than the seasonal naive baseline over all folds (average MAE 34.1 vs 43.4 EUR/MWh).

## 4. Forecast for January 2027

- Average predicted spread: **47.9 EUR/MWh** = **2.11 EUR saved per 44 kWh charge** (before VAT)
- Best day for smart charging: 2027-01-25 (57.9 EUR/MWh)
- Smallest benefit: 2027-01-01 (37.1 EUR/MWh)

| date | weekday | prediction_eur_per_mwh | lower_80_eur_per_mwh | upper_80_eur_per_mwh | savings_eur_per_charge |
|---|---|---|---|---|---|
| 2027-01-01 | Friday | 37.11 | 3.10 | 101.88 | 1.63 |
| 2027-01-02 | Saturday | 41.95 | 7.94 | 106.71 | 1.85 |
| 2027-01-03 | Sunday | 42.48 | 8.47 | 107.25 | 1.87 |
| 2027-01-04 | Monday | 51.49 | 17.48 | 116.25 | 2.27 |
| 2027-01-05 | Tuesday | 45.48 | 11.47 | 110.24 | 2.00 |
| 2027-01-06 | Wednesday | 41.00 | 6.99 | 105.76 | 1.80 |
| 2027-01-07 | Thursday | 49.41 | 15.40 | 114.18 | 2.17 |
| 2027-01-08 | Friday | 44.90 | 10.89 | 109.67 | 1.98 |
| 2027-01-09 | Saturday | 42.76 | 8.75 | 107.53 | 1.88 |
| 2027-01-10 | Sunday | 45.97 | 11.96 | 110.73 | 2.02 |
| 2027-01-11 | Monday | 54.61 | 20.61 | 119.38 | 2.40 |
| 2027-01-12 | Tuesday | 48.11 | 14.10 | 112.87 | 2.12 |
| 2027-01-13 | Wednesday | 47.83 | 13.83 | 112.60 | 2.10 |
| 2027-01-14 | Thursday | 46.55 | 12.54 | 111.32 | 2.05 |
| 2027-01-15 | Friday | 47.01 | 13.01 | 111.78 | 2.07 |
| 2027-01-16 | Saturday | 44.63 | 10.62 | 109.40 | 1.96 |
| 2027-01-17 | Sunday | 47.86 | 13.85 | 112.63 | 2.11 |
| 2027-01-18 | Monday | 56.22 | 22.21 | 120.99 | 2.47 |
| 2027-01-19 | Tuesday | 49.63 | 15.62 | 114.40 | 2.18 |
| 2027-01-20 | Wednesday | 49.11 | 15.10 | 113.87 | 2.16 |
| 2027-01-21 | Thursday | 47.97 | 13.97 | 112.74 | 2.11 |
| 2027-01-22 | Friday | 48.66 | 14.65 | 113.43 | 2.14 |
| 2027-01-23 | Saturday | 46.79 | 12.78 | 111.56 | 2.06 |
| 2027-01-24 | Sunday | 49.14 | 15.13 | 113.90 | 2.16 |
| 2027-01-25 | Monday | 57.91 | 23.90 | 122.68 | 2.55 |
| 2027-01-26 | Tuesday | 51.36 | 17.35 | 116.13 | 2.26 |
| 2027-01-27 | Wednesday | 50.79 | 16.78 | 115.55 | 2.23 |
| 2027-01-28 | Thursday | 49.73 | 15.72 | 114.49 | 2.19 |
| 2027-01-29 | Friday | 50.30 | 16.29 | 115.07 | 2.21 |
| 2027-01-30 | Saturday | 48.75 | 14.74 | 113.52 | 2.15 |
| 2027-01-31 | Sunday | 50.75 | 16.74 | 115.51 | 2.23 |

## 5. Accuracy diagnostics

**Error by forecast horizon** (MAE, EUR/MWh, all folds) - figure 09:

| Horizon | ensemble | seasonal_naive_7 |
|---|---|---|
| days 1-7 | 33.29 | 43.05 |
| days 8-14 | 36.74 | 43.64 |
| days 15-21 | 31.87 | 41.68 |
| days 22-31 | 34.52 | 45.23 |

**How good could it get?** Forecasts that know each month's true average in advance (impossible in reality) - figure 10:

| Forecast | MAE past Januaries | MAE all folds |
|---|---|---|
| Baseline (same weekday last week) | 22.79 | 43.39 |
| Our model (ensemble) | 16.19 | 34.07 |
| Perfect monthly average + our pattern | 15.25 | 28.48 |
| Perfect monthly average, flat | 16.27 | 28.56 |

- Even a perfect monthly level would reduce our error by at most 6 % (past Januaries), 16 % (all folds). The rest is day-to-day noise (wind, cold snaps) that cannot be known weeks ahead.
- 80 % prediction interval, out-of-sample coverage: 79 % of days overall, 86 % in past Januaries (target 80 %).
- Monthly average in past Januaries off by 19 % on average (baseline 23 %): Jan 2020: +35 %, Jan 2021: -7 %, Jan 2022: +16 %, Jan 2023: -4 %, Jan 2024: -10 %, Jan 2025: -22 %, Jan 2026: -39 %

## 6. Reality check (January 2027 so far)

- Days with known actual values: 1
- MAE 44.1 EUR/MWh, RMSE 44.1, bias -44.1
- Figure: `reports/figures/08_january_2027_forecast_vs_actual.png`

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
- `reports/figures/08_january_2027_forecast_vs_actual.png`
- `reports/figures/09_accuracy_by_horizon.png`
- `reports/figures/10_accuracy_ceiling.png`
