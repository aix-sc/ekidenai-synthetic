# Calibration (v2)

Version 2 of the generator is tuned so that a generated dataset has about the same distributions as the EKIDEN.AI research dataset (`ekidenai_research` in BigQuery).

## What was used

[`real_aggregates.sql`](real_aggregates.sql) was run once on the research dataset (2025-12-01 to 2026-12-01, athletes with at least 20 runs that have a FIT file). It returns group statistics only:

- deciles (10th to 90th percentile) and shares, never minima, maxima or single values;
- every statistic covers at least 10 athletes.

No row of the research dataset was copied, and no individual athlete is modelled. The aggregate values are not published in this repository, except a few shares that the generator uses directly as constants (weekday shares of runs and typing-error rates of personal bests).

## What was matched

| Area | Statistics |
| --- | --- |
| Athletes | gender, age, height and weight by gender; share of missing gender, country, watch maker and training frequency |
| Personal bests | share missing; share of filled values that are implausible (typing errors) |
| Training | weekly distance per athlete; runs per week; weeks with any run; weekday of runs; local start hour |
| Runs | share of interval sessions; distance, duration, pace and average heart rate of continuous and interval runs; reps and rep distance |
| Drift | decoupling of continuous and interval runs; median decoupling per athlete; decoupling by watch temperature; fade index |
| Watch | watch temperature and cadence during runs |
| Mornings and nights | resting heart rate, its day-to-day spread, HRV and maximum heart rate per athlete; hours of sleep; share of athletes with sleep and resting heart-rate data |
| Races | share of athletes with races; races per athlete; race distances |

The generator's parameters for these are named constants and rules in [`ekidenai_synthetic/generator.py`](../ekidenai_synthetic/generator.py) (for example `VDOT_MEAN`, `VOLUME_KM`, `HR_SCALE`, `HEAT_DRIFT`, `TEMP_WRIST`, `WEEKDAY_W`, `PB_TYPO_RATE`).

## Checking a dataset

With the aggregates file (ask the maintainers if you work on the research dataset):

```sh
python calibration/compare.py REAL_CSV --athletes 200 --seed 1      # generates in memory and compares
python calibration/validate.py REAL_CSV data [data/_truth.parquet]  # compares a generated folder
```

For the published v2.0.0 dataset, the medians are within about 3% of the real ones for paces, heart rates, sleep, watch temperature, cadence and resting heart rate, and within about 15% for weekly distance, run distance and run duration. The tails differ more: the shortest runs are a little longer here, real runners above the 90th percentile run more per week, runs per week are capped at 7 here, and the decoupling of interval sessions is narrower here.

## Not matched on purpose

- `menu_id` is filled in for every run, because it is the answer key for workout classification. In the research dataset it is mostly empty.
- Hidden true values (durability, heat sensitivity and so on) exist only here. Their relations to observable data follow the documented rules, not the research dataset.
