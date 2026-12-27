# 3. Modelling and evaluation approach

## The forecasting situation

On 31 December 2026 we know all prices up to and including 31 December (day-ahead prices for
a day are published at noon the day before). We must forecast 1-31 January 2027, i.e.
**1 to 31 days ahead, with no future information** (no weather forecast reaches that far).

What is predictable:

- **weekday vs. weekend** - less industry demand on weekends, smaller evening peaks
- **public holidays** - 1 and 6 January behave like Sundays
- **the current price level** - recent weeks tell us where gas and power prices stand
- **season** - winter evenings are reliably expensive

What is not predictable a month ahead: daily wind (windy days make the whole day cheap),
gas-price shocks, outages, cold snaps.

## Models

| Model | Idea | Why it is in the comparison |
|---|---|---|
| `naive_last` | every future day = last known day | simplest possible baseline |
| `seasonal_naive_7` | same weekday last week | **reference baseline** for relative errors |
| `weekday_profile_4w` | mean of the same weekday over the last 4 weeks; holidays treated as Sundays | strong, explainable baseline |
| `holt_winters` | exponential smoothing with damped trend and weekly seasonality, on log scale | classical statistical model |
| `sarima` | SARIMA(1,0,1)(1,0,1)[7] on log scale | classical statistical model |
| `huber_direct` | robust linear regression | ML, robust to price spikes |
| `gbm_direct` | gradient boosting with absolute-error loss | ML, captures non-linear effects |
| `ensemble` | average of `gbm_direct`, `holt_winters`, `sarima` | one ML + two statistical models: they make different errors, so the average is more robust |

### The "direct" ML models

Instead of predicting one day and feeding the result back (recursive), the ML models learn
directly "what will the KPI be *h* days after the origin", for h = 1..31. Each training row
combines

- **origin features** (known at the forecast day): last value, 7-, 28- and 91-day means, 28-day
  volatility and maximum, mean of the same weekday over the last 4 weeks;
- **target-day features**: weekday (holidays = Sunday), holiday flag, Christmas/New-Year period,
  season (day-of-year sine/cosine), horizon.

Prices move between very different regimes (e.g. 2022 energy crisis), so all KPI-based
features and the target are **divided by the current level** (mean of the last 28 days). The
models learn relative patterns ("Mondays are 15 % above the recent level") that transfer across
regimes. Inspiration: last year's capstone project on electricity prices (github.com/KePeterZ/tis3-project) found a Huber regression with lag features to be
the strongest model; we extend that idea with a direct multi-horizon setup and level scaling.

## Evaluation: backtesting

We repeat the real situation many times in the past. A model only ever sees data up to the
fold origin.

- **January folds:** origin 31 Dec of year Y-1, forecast 1-31 Jan of year Y (2020-2026).
- **Rolling folds:** origin = last day of a month, forecast the whole next month
  (most recent 24 months).

Metrics:

- **MAE** (EUR/MWh) - average absolute error, main measure
- **RMSE** - punishes big misses
- **Bias** - systematic over-/under-forecasting
- **relMAE** - MAE divided by the MAE of `seasonal_naive_7` in the same fold; scale-free, so the
  2022 crisis does not dominate. Averaged with the geometric mean. < 1 = better than baseline.

MAPE is not used: the KPI can be close to zero on windy days, which makes percentage errors
explode.

**Model selection:** selection score = 0.5 x relMAE(all folds) + 0.5 x relMAE(January folds).
The task is a January forecast, so past Januaries count half; but there are only 7 of them, so
all 31 folds count too. The lowest score is used for the final forecast (automatically, see
`reports/backtest_summary.csv`).

Note on honesty: the ensemble members and the selection score were fixed after a first look at
the real backtest results (ML and statistical models were good in different situations). This
makes the backtest slightly optimistic - the real test is January 2027.

## Prediction intervals

The 80 % interval comes from the chosen model's own backtest errors: the 10 % and 90 %
quantiles of `(actual - forecast) / level` are scaled with the current level. It shows how
uncertain a month-ahead forecast of an energy price spread is.

## Accuracy diagnostics (`chargewise/diagnostics.py`)

Run automatically in the report step:

- **Error by horizon** (figure 09) - does the error grow from day 1 to day 31?
- **Perfect-knowledge ceiling** (figure 10) - the error of forecasts that know each month's true
  average in advance. The gap to our model is the most that any better *level* forecast (gas
  prices, futures, ...) could gain; the rest is day-to-day weather noise.
- **Interval coverage** - out-of-sample (leave-one-fold-out): do the 80 % intervals contain the
  real value about 80 % of the time?
- **Monthly level** - how far the predicted January average was from the real one.
