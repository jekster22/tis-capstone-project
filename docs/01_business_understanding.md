# 1. Business understanding

## The situation

- Austria's fleet of electric cars is growing fast, and much of the charging happens at home with a wallbox.
- More and more households have a **dynamic electricity tariff**: the price they pay follows the
  day-ahead market price hour by hour.
- Most drivers come home around 18:00, plug in, and the wallbox starts charging immediately.
  That is exactly when electricity is most expensive (people cook, heat and light their homes;
  there is no solar power).
- A **smart wallbox** (for example from the Linz-based manufacturer KEBA) can wait and charge
  in the cheapest hours of the day instead, usually at night.

## The business question

> How much is smart charging worth on each day of January 2027?

On some days the difference between evening and night prices is large (smart charging saves a
lot), on others it is almost zero (e.g. windy days when even evening power is cheap).

## Who would use the forecast

| User | Use |
|---|---|
| Wallbox manufacturers (e.g. KEBA) | Show customers the value of smart charging, decide when to push smart-charging features, plan marketing |
| EV drivers with a dynamic tariff | "Tomorrow smart charging saves you about 3 EUR" |
| Energy suppliers / aggregators | Estimate how much flexible EV demand they can shift to the night |

## Why the spread is the saving

A customer on a dynamic tariff pays roughly *market price + fixed supplier markup + grid fees +
taxes* per kWh. The markup and grid fees are the same in every hour, so they cancel when we
compare evening and night. What is left is the market price difference - our KPI (plus VAT).

`Saving per charge (EUR) = spread (EUR/MWh) / 1000 x 44 kWh`

## Assumptions (stated openly)

1. The customer has a dynamic tariff that follows the day-ahead price.
2. "Dumb" charging = plug in at 18:00 and charge for 4 hours (typical commuter).
3. "Smart" charging = the 4 cheapest hours of the same calendar day.
4. One charge = 44 kWh (11 kW wallbox x 4 h).

We forecast **how much smart charging is worth each day** - not how much real KEBA customers
actually saved (no such public data exists).

## Success criteria

- **Data science:** our forecasts for 1-31 January 2027 are clearly more accurate than simple
  baselines (e.g. "same weekday last week"), measured with MAE on historical backtests and on
  the real January 2027 values.
- **Business:** the forecast is easy to translate into "EUR saved per charge" for each day.
