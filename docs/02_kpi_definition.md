# 2. KPI definition and how to verify it

## Definition

**Smart-charging spread (EUR/MWh)**, one value per calendar day:

```
spread(day) = mean hourly day-ahead price 18:00-22:00
            - mean of the 4 cheapest hourly prices of the same day
```

| Detail | Choice |
|---|---|
| Data | ENTSO-E Transparency Platform, *Energy Prices - Day-ahead Prices*, bidding zone **Austria (AT)** |
| Unit | EUR/MWh |
| Time zone | Europe/Vienna; a "day" is 00:00-24:00 local time |
| Evening window | hours starting 18:00, 19:00, 20:00, 21:00 (= 18:00-22:00) |
| Cheapest hours | the 4 lowest hourly prices of the same calendar day (any hours) |
| 15-minute prices | since 1 Oct 2025 the market clears per 15 minutes; the four quarter-hour prices of each hour are averaged to an hourly price first |
| Daylight saving | days with 23 or 25 hours are valid; all their hours are used |
| Validity | a day needs at least 23 hourly prices and all 4 evening hours |

Because the 4 cheapest hours are never more expensive than any other 4 hours, the KPI is
always >= 0.

The code is in `chargewise/data_preparation.py` (`compute_daily_kpi`) and is unit-tested in
`tests/test_kpi.py` (normal day, 15-minute input, DST days, missing hours).

## Forecast target

31 values: the KPI for every day from **1 January 2027 to 31 January 2027**, stored in
`predictions/predictions.parquet`:

| column | type | example |
|---|---|---|
| `date` | timestamp (day) | 2027-01-01 |
| `kpi` | string | `smart_charging_spread_eur_per_mwh` |
| `prediction` | float, EUR/MWh | 42.7 |

## How to verify our predictions (for graders)

1. Download the Austrian day-ahead prices for 1-31 January 2027 from ENTSO-E
   (web export or API), or simply run `python main.py --steps acquire,prepare` in this repo.
2. Apply the definition above (or use `compute_daily_kpi`).
3. Compare with `predictions/predictions.parquet`, e.g. mean absolute error.

```python
import pandas as pd
from chargewise.config import get_paths, KPI_NAME
from chargewise.data_preparation import load_daily_kpi

paths = get_paths()
actual = load_daily_kpi(paths)[KPI_NAME]
pred = pd.read_parquet("predictions/predictions.parquet").set_index("date")["prediction"]
both = pd.concat([pred, actual.reindex(pred.index)], axis=1, keys=["pred", "actual"]).dropna()
print("MAE:", (both["pred"] - both["actual"]).abs().mean())
```
