-- Aggregates of the EKIDEN.AI research dataset used to calibrate the synthetic dataset (v2).
-- Run in BigQuery from the ekidenai-research project. Output: one row per statistic.
-- Only group statistics: every row describes at least 10 athletes; no row-level values, no minima/maxima.
-- Window: 2025-12-01 to 2026-12-01 (UTC). Athletes: at least 20 runs with a FIT file in the window.

DECLARE w_from TIMESTAMP DEFAULT TIMESTAMP '2025-12-01';
DECLARE w_to TIMESTAMP DEFAULT TIMESTAMP '2026-12-01';

CREATE TEMP TABLE sess AS
SELECT s.activity_id, s.athlete_id, s.start_time, s.start_time_local, s.distance_m, s.duration_s, s.avg_pace, s.avg_hr,
  s.shape, s.reps, s.rep_distance_m, s.fade_index, s.decoupling, s.menu_id, s.manufacturer
FROM `ekidenai-research.ekidenai_research.fit_sessions` s
WHERE s.start_time >= w_from AND s.start_time < w_to AND s.sport = 'running'
  AND s.duration_s BETWEEN 600 AND 6 * 3600 AND s.distance_m BETWEEN 1000 AND 60000
  AND s.avg_pace BETWEEN 150 AND 600;

CREATE TEMP TABLE ath AS
SELECT athlete_id, COUNT(*) AS runs
FROM sess GROUP BY athlete_id HAVING COUNT(*) >= 20;

CREATE TEMP TABLE out_rows (section STRING, key STRING, stat STRING, value FLOAT64, n_athletes INT64);

-- ---------------------------------------------------------------- deciles helper pattern:
-- APPROX_QUANTILES(CAST(x AS FLOAT64), 10) -> p10..p90 (offsets 1..9)

-- A. Athletes ---------------------------------------------------------------------------
INSERT out_rows
SELECT 'athletes', CONCAT('gender=', IFNULL(a.gender, 'null')), 'share',
  COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(*)
FROM `ekidenai-research.ekidenai_research.athletes` a JOIN ath USING (athlete_id)
GROUP BY a.gender;

INSERT out_rows
SELECT 'athletes', CONCAT('country=', IFNULL(a.country, 'null')), 'share',
  COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(*)
FROM `ekidenai-research.ekidenai_research.athletes` a JOIN ath USING (athlete_id)
GROUP BY a.country;

INSERT out_rows
SELECT 'athletes', CONCAT('watch=', IFNULL(LOWER(a.watch_manufacturer), 'null')), 'share',
  COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(*)
FROM `ekidenai-research.ekidenai_research.athletes` a JOIN ath USING (athlete_id)
GROUP BY 2;

INSERT out_rows
SELECT 'athletes', CONCAT('training_frequency=', IFNULL(a.training_frequency, 'null')), 'share',
  COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(*)
FROM `ekidenai-research.ekidenai_research.athletes` a JOIN ath USING (athlete_id)
GROUP BY a.training_frequency;

INSERT out_rows
SELECT 'athletes', CONCAT(k, ' gender=', g), CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (
  SELECT 'age' AS k, gender AS g, APPROX_QUANTILES(CAST(2026 - birth_year AS FLOAT64), 10) AS qs, COUNT(*) AS n
  FROM `ekidenai-research.ekidenai_research.athletes` JOIN ath USING (athlete_id)
  WHERE birth_year BETWEEN 1940 AND 2010 GROUP BY gender
  UNION ALL
  SELECT 'height_cm', gender, APPROX_QUANTILES(CAST(height_cm AS FLOAT64), 10), COUNT(*)
  FROM `ekidenai-research.ekidenai_research.athletes` JOIN ath USING (athlete_id)
  WHERE height_cm BETWEEN 130 AND 210 GROUP BY gender
  UNION ALL
  SELECT 'weight_kg', gender, APPROX_QUANTILES(CAST(weight_kg AS FLOAT64), 10), COUNT(*)
  FROM `ekidenai-research.ekidenai_research.athletes` JOIN ath USING (athlete_id)
  WHERE weight_kg BETWEEN 30 AND 130 GROUP BY gender
), UNNEST(qs) AS q WITH OFFSET o
WHERE o BETWEEN 1 AND 9 AND n >= 10 AND g IS NOT NULL;

-- Self-reported PBs: missing share, and deciles within plausible ranges, by gender
INSERT out_rows
SELECT 'pb', col, 'missing_share', AVG(IF(v IS NULL, 1, 0)), COUNT(*)
FROM `ekidenai-research.ekidenai_research.athletes` a JOIN ath USING (athlete_id),
  UNNEST([STRUCT('pb_5k_sec' AS col, a.pb_5k_sec AS v), ('pb_10k_sec', a.pb_10k_sec),
          ('pb_half_sec', a.pb_half_sec), ('pb_full_sec', a.pb_full_sec)])
GROUP BY col;

INSERT out_rows
SELECT 'pb', CONCAT(col, ' gender=', g), CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (
  SELECT col, a.gender AS g, APPROX_QUANTILES(CAST(v AS FLOAT64), 10) AS qs, COUNT(*) AS n
  FROM `ekidenai-research.ekidenai_research.athletes` a JOIN ath USING (athlete_id),
    UNNEST([STRUCT('pb_5k_sec' AS col, a.pb_5k_sec AS v, 840 AS lo, 3600 AS hi),
            ('pb_10k_sec', a.pb_10k_sec, 1700, 7200), ('pb_half_sec', a.pb_half_sec, 3600, 14400),
            ('pb_full_sec', a.pb_full_sec, 7200, 28800)])
  WHERE v BETWEEN lo AND hi GROUP BY col, a.gender
), UNNEST(qs) AS q WITH OFFSET o
WHERE o BETWEEN 1 AND 9 AND n >= 10 AND g IS NOT NULL;

-- Share of filled PBs outside the plausible range (typing errors)
INSERT out_rows
SELECT 'pb', col, 'implausible_share_of_filled', AVG(IF(v NOT BETWEEN lo AND hi, 1, 0)), COUNT(*)
FROM `ekidenai-research.ekidenai_research.athletes` a JOIN ath USING (athlete_id),
  UNNEST([STRUCT('pb_5k_sec' AS col, a.pb_5k_sec AS v, 840 AS lo, 3600 AS hi),
          ('pb_10k_sec', a.pb_10k_sec, 1700, 7200), ('pb_half_sec', a.pb_half_sec, 3600, 14400),
          ('pb_full_sec', a.pb_full_sec, 7200, 28800)])
WHERE v IS NOT NULL GROUP BY col HAVING COUNT(*) >= 10;

-- B. Training volume (per athlete, then across athletes) ----------------------------------
CREATE TEMP TABLE weekly AS
SELECT athlete_id, DATE_TRUNC(DATE(start_time), WEEK(MONDAY)) AS wk, SUM(distance_m) / 1000 AS km, COUNT(*) AS runs
FROM sess JOIN ath USING (athlete_id) GROUP BY athlete_id, wk;

INSERT out_rows
SELECT 'volume', k, CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (
  SELECT 'athlete_median_weekly_km' AS k, APPROX_QUANTILES(CAST(m_km AS FLOAT64), 10) AS qs, COUNT(*) AS n
  FROM (SELECT athlete_id, APPROX_QUANTILES(CAST(km AS FLOAT64), 2)[OFFSET(1)] AS m_km FROM weekly GROUP BY athlete_id)
  UNION ALL
  SELECT 'athlete_median_runs_per_week', APPROX_QUANTILES(CAST(m_runs AS FLOAT64), 10), COUNT(*)
  FROM (SELECT athlete_id, APPROX_QUANTILES(CAST(runs AS FLOAT64), 2)[OFFSET(1)] AS m_runs FROM weekly GROUP BY athlete_id)
  UNION ALL
  SELECT 'athlete_active_weeks', APPROX_QUANTILES(CAST(w AS FLOAT64), 10), COUNT(*)
  FROM (SELECT athlete_id, COUNT(*) AS w FROM weekly GROUP BY athlete_id)
), UNNEST(qs) AS q WITH OFFSET o
WHERE o BETWEEN 1 AND 9 AND n >= 10;

-- Activity types (all sports) among the selected athletes
INSERT out_rows
SELECT 'activities', CONCAT('type=', IFNULL(type, 'null')), 'share', COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(DISTINCT athlete_id)
FROM `ekidenai-research.ekidenai_research.activities` JOIN ath USING (athlete_id)
WHERE start_time >= w_from AND start_time < w_to AND COALESCE(duplicated, FALSE) = FALSE
GROUP BY type HAVING COUNT(DISTINCT athlete_id) >= 10;

-- Weekday and local start hour of runs
INSERT out_rows
SELECT 'runs', CONCAT('weekday=', CAST(EXTRACT(DAYOFWEEK FROM SAFE_CAST(REPLACE(SUBSTR(start_time_local, 1, 19), "T", " ") AS DATETIME)) AS STRING)), 'share',
  COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(DISTINCT athlete_id)
FROM sess JOIN ath USING (athlete_id) WHERE start_time_local IS NOT NULL GROUP BY 2;

INSERT out_rows
SELECT 'runs', CONCAT('start_hour_local=', CAST(EXTRACT(HOUR FROM SAFE_CAST(REPLACE(SUBSTR(start_time_local, 1, 19), "T", " ") AS DATETIME)) AS STRING)), 'share',
  COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(DISTINCT athlete_id)
FROM sess JOIN ath USING (athlete_id) WHERE start_time_local IS NOT NULL GROUP BY 2
HAVING COUNT(DISTINCT athlete_id) >= 10;

-- C. Sessions -----------------------------------------------------------------------------
INSERT out_rows
SELECT 'sessions', CONCAT('shape=', IFNULL(shape, 'null')), 'share', COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(DISTINCT athlete_id)
FROM sess JOIN ath USING (athlete_id) GROUP BY shape;

INSERT out_rows
SELECT 'sessions', CONCAT('menu_id=', IFNULL(menu_id, 'null')), 'share', COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(DISTINCT athlete_id)
FROM sess JOIN ath USING (athlete_id) GROUP BY menu_id HAVING COUNT(DISTINCT athlete_id) >= 10;

INSERT out_rows
SELECT 'sessions', CONCAT(k, ' shape=', sh), CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (
  SELECT 'distance_km' AS k, shape AS sh, APPROX_QUANTILES(CAST(distance_m / 1000 AS FLOAT64), 10) AS qs, COUNT(DISTINCT athlete_id) AS n
  FROM sess JOIN ath USING (athlete_id) GROUP BY shape
  UNION ALL
  SELECT 'duration_min', shape, APPROX_QUANTILES(CAST(duration_s / 60 AS FLOAT64), 10), COUNT(DISTINCT athlete_id)
  FROM sess JOIN ath USING (athlete_id) GROUP BY shape
  UNION ALL
  SELECT 'avg_pace_s_per_km', shape, APPROX_QUANTILES(CAST(avg_pace AS FLOAT64), 10), COUNT(DISTINCT athlete_id)
  FROM sess JOIN ath USING (athlete_id) GROUP BY shape
  UNION ALL
  SELECT 'avg_hr', shape, APPROX_QUANTILES(CAST(avg_hr AS FLOAT64), 10), COUNT(DISTINCT athlete_id)
  FROM sess JOIN ath USING (athlete_id) WHERE avg_hr BETWEEN 80 AND 210 GROUP BY shape
  UNION ALL
  SELECT 'decoupling_pct', shape, APPROX_QUANTILES(CAST(decoupling AS FLOAT64), 10), COUNT(DISTINCT athlete_id)
  FROM sess JOIN ath USING (athlete_id) WHERE decoupling BETWEEN -30 AND 30 GROUP BY shape
  UNION ALL
  SELECT 'fade_index_pct', shape, APPROX_QUANTILES(CAST(fade_index AS FLOAT64), 10), COUNT(DISTINCT athlete_id)
  FROM sess JOIN ath USING (athlete_id) WHERE fade_index BETWEEN -30 AND 30 GROUP BY shape
  UNION ALL
  SELECT 'reps', shape, APPROX_QUANTILES(CAST(reps AS FLOAT64), 10), COUNT(DISTINCT athlete_id)
  FROM sess JOIN ath USING (athlete_id) WHERE reps IS NOT NULL GROUP BY shape
  UNION ALL
  SELECT 'rep_distance_m', shape, APPROX_QUANTILES(CAST(rep_distance_m AS FLOAT64), 10), COUNT(DISTINCT athlete_id)
  FROM sess JOIN ath USING (athlete_id) WHERE rep_distance_m IS NOT NULL GROUP BY shape
), UNNEST(qs) AS q WITH OFFSET o
WHERE o BETWEEN 1 AND 9 AND n >= 10 AND sh IS NOT NULL;

-- Per-athlete median decoupling of continuous runs >= 40 min (durability spread between athletes)
INSERT out_rows
SELECT 'sessions', 'athlete_median_decoupling_continuous_40min', CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (
  SELECT APPROX_QUANTILES(CAST(m AS FLOAT64), 10) AS qs, COUNT(*) AS n FROM (
    SELECT athlete_id, APPROX_QUANTILES(CAST(decoupling AS FLOAT64), 2)[OFFSET(1)] AS m
    FROM sess JOIN ath USING (athlete_id)
    WHERE shape = 'continuous' AND duration_s >= 2400 AND decoupling BETWEEN -30 AND 30
    GROUP BY athlete_id HAVING COUNT(*) >= 5)
), UNNEST(qs) AS q WITH OFFSET o WHERE o BETWEEN 1 AND 9 AND n >= 10;

-- D. Temperature and decoupling (device temperature, continuous runs >= 40 min) -----------
CREATE TEMP TABLE run_temp AS
SELECT activity_id, AVG(temp_c) AS temp, AVG(cadence) AS cad
FROM `ekidenai-research.ekidenai_research.fit_records`
WHERE start_time >= w_from AND start_time < w_to
GROUP BY activity_id;

INSERT out_rows
SELECT 'temp', CONCAT('device_temp_bin=', CAST(b AS STRING)), s, v, n
FROM (
  SELECT CAST(FLOOR(t.temp / 5) * 5 AS INT64) AS b,
    APPROX_QUANTILES(CAST(s.decoupling AS FLOAT64), 2)[OFFSET(1)] AS med, AVG(s.decoupling) AS mean, COUNT(*) AS runs,
    COUNT(DISTINCT s.athlete_id) AS n
  FROM sess s JOIN ath USING (athlete_id) JOIN run_temp t USING (activity_id)
  WHERE s.shape = 'continuous' AND s.duration_s >= 2400 AND s.decoupling BETWEEN -30 AND 30 AND t.temp BETWEEN -10 AND 50
  GROUP BY b
), UNNEST([STRUCT('decoupling_median' AS s, med AS v), ('decoupling_mean', mean), ('runs', CAST(runs AS FLOAT64))])
WHERE n >= 10;

INSERT out_rows
SELECT 'temp', 'device_temp_c_runs', CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (SELECT APPROX_QUANTILES(CAST(t.temp AS FLOAT64), 10) AS qs, COUNT(DISTINCT s.athlete_id) AS n
      FROM sess s JOIN ath USING (athlete_id) JOIN run_temp t USING (activity_id) WHERE t.temp BETWEEN -10 AND 50),
  UNNEST(qs) AS q WITH OFFSET o WHERE o BETWEEN 1 AND 9 AND n >= 10;

INSERT out_rows
SELECT 'runs', 'avg_cadence_spm', CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (SELECT APPROX_QUANTILES(CAST(t.cad AS FLOAT64), 10) AS qs, COUNT(DISTINCT s.athlete_id) AS n
      FROM sess s JOIN ath USING (athlete_id) JOIN run_temp t USING (activity_id) WHERE t.cad BETWEEN 120 AND 220),
  UNNEST(qs) AS q WITH OFFSET o WHERE o BETWEEN 1 AND 9 AND n >= 10;

-- E. Heart-rate metrics and sleep (per athlete medians, then deciles across athletes) ------
INSERT out_rows
SELECT 'daily', k, CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (
  SELECT 'athlete_median_resting_hr' AS k, APPROX_QUANTILES(CAST(m AS FLOAT64), 10) AS qs, COUNT(*) AS n FROM (
    SELECT athlete_id, APPROX_QUANTILES(CAST(resting_hr AS FLOAT64), 2)[OFFSET(1)] AS m
    FROM `ekidenai-research.ekidenai_research.hr_metrics` JOIN ath USING (athlete_id)
    WHERE measured_at >= w_from AND measured_at < w_to AND resting_hr BETWEEN 30 AND 110
    GROUP BY athlete_id HAVING COUNT(*) >= 20)
  UNION ALL
  SELECT 'athlete_sd_resting_hr', APPROX_QUANTILES(CAST(sd AS FLOAT64), 10), COUNT(*) FROM (
    SELECT athlete_id, STDDEV(resting_hr) AS sd
    FROM `ekidenai-research.ekidenai_research.hr_metrics` JOIN ath USING (athlete_id)
    WHERE measured_at >= w_from AND measured_at < w_to AND resting_hr BETWEEN 30 AND 110
    GROUP BY athlete_id HAVING COUNT(*) >= 20)
  UNION ALL
  SELECT 'athlete_median_hrv', APPROX_QUANTILES(CAST(m AS FLOAT64), 10), COUNT(*) FROM (
    SELECT athlete_id, APPROX_QUANTILES(CAST(hrv AS FLOAT64), 2)[OFFSET(1)] AS m
    FROM `ekidenai-research.ekidenai_research.hr_metrics` JOIN ath USING (athlete_id)
    WHERE measured_at >= w_from AND measured_at < w_to AND hrv BETWEEN 5 AND 250
    GROUP BY athlete_id HAVING COUNT(*) >= 20)
  UNION ALL
  SELECT 'athlete_median_max_hr', APPROX_QUANTILES(CAST(m AS FLOAT64), 10), COUNT(*) FROM (
    SELECT athlete_id, APPROX_QUANTILES(CAST(max_hr AS FLOAT64), 2)[OFFSET(1)] AS m
    FROM `ekidenai-research.ekidenai_research.hr_metrics` JOIN ath USING (athlete_id)
    WHERE measured_at >= w_from AND measured_at < w_to AND max_hr BETWEEN 120 AND 230
    GROUP BY athlete_id HAVING COUNT(*) >= 5)
  UNION ALL
  SELECT 'sleep_hours_night', APPROX_QUANTILES(CAST(duration_s / 3600 AS FLOAT64), 10), COUNT(DISTINCT athlete_id)
  FROM `ekidenai-research.ekidenai_research.sleeps` JOIN ath USING (athlete_id)
  WHERE measured_at >= w_from AND measured_at < w_to AND COALESCE(nap, FALSE) = FALSE AND duration_s BETWEEN 7200 AND 50400
  UNION ALL
  SELECT 'sleep_nights_per_athlete', APPROX_QUANTILES(CAST(c AS FLOAT64), 10), COUNT(*) FROM (
    SELECT athlete_id, COUNT(*) AS c FROM `ekidenai-research.ekidenai_research.sleeps` JOIN ath USING (athlete_id)
    WHERE measured_at >= w_from AND measured_at < w_to AND COALESCE(nap, FALSE) = FALSE GROUP BY athlete_id)
  UNION ALL
  SELECT 'hr_metric_days_per_athlete', APPROX_QUANTILES(CAST(c AS FLOAT64), 10), COUNT(*) FROM (
    SELECT athlete_id, COUNT(DISTINCT DATE(measured_at)) AS c FROM `ekidenai-research.ekidenai_research.hr_metrics` JOIN ath USING (athlete_id)
    WHERE measured_at >= w_from AND measured_at < w_to AND resting_hr IS NOT NULL GROUP BY athlete_id)
), UNNEST(qs) AS q WITH OFFSET o
WHERE o BETWEEN 1 AND 9 AND n >= 10;

INSERT out_rows
SELECT 'daily', 'share_of_athletes_with_sleep', 'share', COUNT(DISTINCT s.athlete_id) / (SELECT COUNT(*) FROM ath), (SELECT COUNT(*) FROM ath)
FROM `ekidenai-research.ekidenai_research.sleeps` s JOIN ath USING (athlete_id)
WHERE s.measured_at >= w_from AND s.measured_at < w_to;

INSERT out_rows
SELECT 'daily', 'share_of_athletes_with_resting_hr', 'share', COUNT(DISTINCT h.athlete_id) / (SELECT COUNT(*) FROM ath), (SELECT COUNT(*) FROM ath)
FROM `ekidenai-research.ekidenai_research.hr_metrics` h JOIN ath USING (athlete_id)
WHERE h.measured_at >= w_from AND h.measured_at < w_to AND h.resting_hr IS NOT NULL;

-- F. Races --------------------------------------------------------------------------------
INSERT out_rows
SELECT 'events', CONCAT('race_distance=', IFNULL(distance, 'null')), 'share', COUNT(*) / SUM(COUNT(*)) OVER (), COUNT(DISTINCT athlete_id)
FROM `ekidenai-research.ekidenai_research.events` JOIN ath USING (athlete_id)
WHERE type = 'race' AND start_at >= w_from AND start_at < w_to GROUP BY distance HAVING COUNT(DISTINCT athlete_id) >= 10;

INSERT out_rows
SELECT 'events', 'races_per_athlete_with_races', CONCAT('p', CAST(o * 10 AS STRING)), q, n
FROM (SELECT APPROX_QUANTILES(CAST(c AS FLOAT64), 10) AS qs, COUNT(*) AS n FROM (
        SELECT athlete_id, COUNT(*) AS c FROM `ekidenai-research.ekidenai_research.events` JOIN ath USING (athlete_id)
        WHERE type = 'race' AND start_at >= w_from AND start_at < w_to GROUP BY athlete_id)),
  UNNEST(qs) AS q WITH OFFSET o WHERE o BETWEEN 1 AND 9 AND n >= 10;

INSERT out_rows
SELECT 'events', 'share_of_athletes_with_races', 'share', COUNT(DISTINCT e.athlete_id) / (SELECT COUNT(*) FROM ath), (SELECT COUNT(*) FROM ath)
FROM `ekidenai-research.ekidenai_research.events` e JOIN ath USING (athlete_id)
WHERE e.type = 'race' AND e.start_at >= w_from AND e.start_at < w_to;

INSERT out_rows SELECT 'meta', 'athletes_selected', 'count', COUNT(*), COUNT(*) FROM ath;

SELECT section, key, stat, ROUND(value, 4) AS value, n_athletes
FROM out_rows WHERE n_athletes >= 10
ORDER BY section, key, stat;
