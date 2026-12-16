# Changelog

## 2.0.0 (2026-12-16)

Distributions calibrated to aggregate statistics of the EKIDEN.AI research dataset (group statistics over at least 10 athletes; see `calibration/`). Same tables and columns as 1.0.0.

- 200 athletes (was 100).
- Most athletes are active for a few months, about a third for most of the year; daily records only in the active period.
- Training: weekly volume and runs per week from the real distributions; a fixed weekly pattern per athlete weighted like the real weekdays; shorter and more varied runs; fewer interval sessions; start hours spread over the day.
- Intervals: rep distances from 100 m to 2,000 m, fewer reps, slower recoveries; most runners speed up through the reps (negative fade index).
- Heart rate: lower resting heart rate, higher maximum heart rate, wider run-to-run drift; `decoupling` is also computed for interval sessions.
- Watch temperature and cadence matched to the real runs.
- Profiles: gender, birth year, height and weight missing for about a third, country for about half, `watch_manufacturer` almost always; about 85% of personal bests missing, typing errors at the real rates.
- Races: about a third of athletes, mostly half and full marathons.
- Sample: 10 athletes, `fit_records` for May 2026.

## 1.0.0 (2026-12-16)

First release: 100 athletes, one year, hand-set distributions.
