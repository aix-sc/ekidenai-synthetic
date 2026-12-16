"""Compares a generated dataset with the real aggregates, using the same definitions as real_aggregates.sql.

python calibration/validate.py REAL_CSV DATA_DIR [TRUTH_PARQUET]
The real aggregates file is not part of this repository.
"""
import sys

import duckdb
import numpy as np
import pandas as pd

real_csv, data = sys.argv[1], sys.argv[2]
truth = sys.argv[3] if len(sys.argv) > 3 else None
c = duckdb.connect()
for t in ["athletes", "fit_sessions", "sleeps", "hr_metrics", "events"]:
    c.sql(f"CREATE VIEW {t} AS SELECT * FROM '{data}/{t}.parquet'")
c.sql(f"CREATE VIEW fit_records AS SELECT * FROM '{data}/fit_records/*.parquet'")
c.sql("CREATE TABLE sess AS SELECT * FROM fit_sessions WHERE duration_s BETWEEN 600 AND 21600 AND distance_m BETWEEN 1000 AND 60000 AND avg_pace BETWEEN 150 AND 600")
c.sql("CREATE TABLE ath AS SELECT athlete_id FROM sess GROUP BY 1 HAVING COUNT(*) >= 20")
real = pd.read_csv(real_csv)


def R(sec, key, stats=("p10", "p50", "p90")):
    r = real[(real.section == sec) & (real.key == key)].set_index("stat").value
    return [round(float(r[s]), 2) if s in r else None for s in stats]


def q(sql):
    return c.sql(sql).fetchall()[0]


def deciles(expr, frm):
    return f"SELECT quantile_cont({expr}, 0.1), quantile_cont({expr}, 0.5), quantile_cont({expr}, 0.9) FROM {frm}"


rows = []


def add(name, sec, key, sql):
    rows.append((name, R(sec, key), [round(x, 1) if x is not None else None for x in q(sql)]))


add("weekly km (athlete median)", "volume", "athlete_median_weekly_km",
    "WITH w AS (SELECT athlete_id, date_trunc('week', start_time) wk, SUM(distance_m) / 1000 km FROM sess JOIN ath USING (athlete_id) GROUP BY ALL),"
    " a AS (SELECT athlete_id, median(km) m FROM w GROUP BY 1) " + deciles("m", "a"))
add("active weeks", "volume", "athlete_active_weeks",
    "WITH w AS (SELECT DISTINCT athlete_id, date_trunc('week', start_time) wk FROM sess JOIN ath USING (athlete_id)),"
    " a AS (SELECT athlete_id, COUNT(*) m FROM w GROUP BY 1) " + deciles("m", "a"))
for label, key, expr in [("distance km", "distance_km", "distance_m / 1000"), ("duration min", "duration_min", "duration_s / 60"),
                         ("pace s/km", "avg_pace_s_per_km", "avg_pace"), ("avg HR", "avg_hr", "avg_hr"), ("decoupling %", "decoupling_pct", "decoupling")]:
    for sh in ("continuous", "intervals"):
        add(f"{label} ({sh})", "sessions", f"{key} shape={sh}", deciles(expr, f"sess JOIN ath USING (athlete_id) WHERE shape = '{sh}' AND {expr} IS NOT NULL"))
add("fade index % (intervals)", "sessions", "fade_index_pct shape=intervals", deciles("fade_index", "sess JOIN ath USING (athlete_id) WHERE fade_index IS NOT NULL"))
add("athlete median decoupling (>= 40 min)", "sessions", "athlete_median_decoupling_continuous_40min",
    "WITH a AS (SELECT athlete_id, median(decoupling) m FROM sess JOIN ath USING (athlete_id) WHERE shape = 'continuous' AND duration_s >= 2400"
    " AND decoupling BETWEEN -30 AND 30 GROUP BY 1 HAVING COUNT(*) >= 5) " + deciles("m", "a"))
add("device temperature °C (runs)", "temp", "device_temp_c_runs",
    "WITH t AS (SELECT activity_id, AVG(temp_c) tc FROM fit_records GROUP BY 1) " + deciles("tc", "t JOIN sess USING (activity_id) JOIN ath USING (athlete_id)"))
add("cadence spm (runs)", "runs", "avg_cadence_spm",
    "WITH t AS (SELECT activity_id, AVG(cadence) cd FROM fit_records GROUP BY 1) " + deciles("cd", "t JOIN sess USING (activity_id) JOIN ath USING (athlete_id)"))
add("resting HR (athlete median)", "daily", "athlete_median_resting_hr",
    "WITH a AS (SELECT athlete_id, median(resting_hr) m FROM hr_metrics JOIN ath USING (athlete_id) GROUP BY 1 HAVING COUNT(*) >= 20) " + deciles("m", "a"))
add("HRV (athlete median)", "daily", "athlete_median_hrv",
    "WITH a AS (SELECT athlete_id, median(hrv) m FROM hr_metrics JOIN ath USING (athlete_id) GROUP BY 1 HAVING COUNT(*) >= 20) " + deciles("m", "a"))
add("max HR (athlete median)", "daily", "athlete_median_max_hr",
    "WITH a AS (SELECT athlete_id, median(max_hr) m FROM hr_metrics JOIN ath USING (athlete_id) GROUP BY 1) " + deciles("m", "a"))
add("sleep hours", "daily", "sleep_hours_night", deciles("duration_s / 3600", "sleeps JOIN ath USING (athlete_id)"))

print(f"{'statistic':42s} {'real p10 / p50 / p90':28s} synthetic p10 / p50 / p90")
for name, r, s in rows:
    print(f"{name:42s} {str(r):28s} {s}")
print("athletes with >= 20 runs:", q("SELECT COUNT(*) FROM ath")[0], "of", q("SELECT COUNT(*) FROM athletes")[0])
print("interval share: real", R("sessions", "shape=intervals", ("share",)), "synthetic", round(q("SELECT AVG((shape = 'intervals')::INT) FROM sess JOIN ath USING (athlete_id)")[0], 3))
print("gender missing: real", R("athletes", "gender=null", ("share",)), "synthetic", round(q("SELECT AVG((gender IS NULL)::INT) FROM athletes JOIN ath USING (athlete_id)")[0], 3))
for col in ("pb_5k_sec", "pb_10k_sec", "pb_half_sec", "pb_full_sec"):
    print(f"{col} missing: real", R("pb", col, ("missing_share",)), "synthetic", round(q(f"SELECT AVG(({col} IS NULL)::INT) FROM athletes JOIN ath USING (athlete_id)")[0], 3))
print("athletes with races: real", R("events", "share_of_athletes_with_races", ("share",)), "synthetic",
      round(q("SELECT COUNT(DISTINCT athlete_id) / (SELECT COUNT(*) FROM ath) FROM events JOIN ath USING (athlete_id)")[0], 3))
if truth:
    t = pd.read_parquet(truth)
    s = c.sql("SELECT athlete_id, median(decoupling) d FROM fit_sessions WHERE shape = 'continuous' AND duration_s >= 2400 GROUP BY 1 HAVING COUNT(*) >= 5").df().merge(t, on="athlete_id")
    print("truth check: corr(athlete median decoupling, durability) =", round(np.corrcoef(s.d, s.durability)[0, 1], 3), "n =", len(s))
