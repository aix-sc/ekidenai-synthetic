"""Writes the generated tables as Parquet with the same column names and types as the EKIDEN.AI research dataset."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .generator import START_DATE, DAYS, Tables, generate_athlete, truth_row

TS = pa.timestamp("us", tz="UTC")
S, I, F, B, D = pa.string(), pa.int64(), pa.float64(), pa.bool_(), pa.date32()

SCHEMAS = {
    "athletes": [("athlete_id", S), ("user_type", S), ("gender", S), ("birth_year", I), ("height_cm", F), ("weight_kg", F),
                 ("body_fat_pct", F), ("country", S), ("watch_manufacturer", S), ("training_frequency", S),
                 ("pb_5k_sec", F), ("pb_10k_sec", F), ("pb_half_sec", F), ("pb_full_sec", F),
                 ("goals", pa.list_(pa.struct([("event", S), ("record_sec", F)]))),
                 ("past_races", pa.list_(pa.struct([("year", I), ("record_sec", F)]))),
                 ("signed_up_at", TS), ("updated_at", TS)],
    "activities": [("activity_id", S), ("athlete_id", S), ("source", S), ("type", S), ("start_time", TS), ("distance_m", F),
                   ("elapsed_s", F), ("moving_s", F), ("avg_speed", F), ("max_speed", F), ("avg_cadence", F), ("avg_hr", F),
                   ("max_hr", F), ("elev_high_m", F), ("elev_low_m", F), ("calories", F), ("vdot_intensity", S), ("hr_tss", F),
                   ("is_hard_workout", B), ("is_long_run", B), ("perceived_effort", I), ("mood", I), ("manual_uploaded", B),
                   ("is_backfill", B), ("duplicated", B), ("has_file", B), ("file_type", S), ("event_id", S),
                   ("created_at", TS), ("updated_at", TS)],
    "fit_sessions": [("activity_id", S), ("athlete_id", S), ("start_time", TS), ("start_time_local", S), ("utc_offset_min", I),
                     ("sport", S), ("sub_sport", S), ("manufacturer", S), ("product", S), ("distance_m", F), ("duration_s", F),
                     ("avg_pace", F), ("avg_hr", F), ("fade_index", F), ("efficiency_factor", F), ("decoupling", F), ("shape", S),
                     ("reps", I), ("rep_distance_m", F), ("rep_duration_s", F), ("recovery_duration_s", F), ("rep_pace", F),
                     ("fingerprint", S), ("segment_basis", S), ("menu_id", S), ("menu_label", S), ("record_count", I), ("pause_count", I)],
    "fit_laps": [("activity_id", S), ("athlete_id", S), ("start_time", TS), ("lap_index", I), ("start_sec", F), ("end_sec", F),
                 ("distance_m", F), ("duration_s", F), ("avg_pace", F), ("avg_hr", F), ("trigger", S), ("step_index", I), ("intensity", S)],
    "fit_records": [("activity_id", S), ("athlete_id", S), ("start_time", TS), ("t", I), ("dist_m", F), ("speed", F), ("hr", F),
                    ("cadence", F), ("alt_m", F), ("power_w", F), ("temp_c", F), ("grade_pct", F)],
    "events": [("record_id", S), ("athlete_id", S), ("type", S), ("owner", S), ("start_at", TS), ("end_at", TS), ("distance", S),
               ("distance_m", F), ("target_sec", F), ("result", S), ("is_main_event", B), ("common_race_id", S), ("activity_id", S)],
    "sleeps": [("record_id", S), ("athlete_id", S), ("source", S), ("measured_at", TS), ("date_local", D), ("duration_s", F),
               ("unmeasurable_s", F), ("deep_s", F), ("light_s", F), ("rem_s", F), ("awake_s", F), ("quality", F), ("nap", B),
               ("duplicated", B)],
    "hr_metrics": [("record_id", S), ("athlete_id", S), ("source", S), ("measured_at", TS), ("resting_hr", F), ("max_hr", F),
                   ("hrv", F), ("hr_reserve", F), ("threshold_hr", F)],
    "body_comps": [("record_id", S), ("athlete_id", S), ("source", S), ("measured_at", TS), ("weight_g", F), ("muscle_mass_g", F),
                   ("bone_mass_g", F), ("body_water_pct", F), ("body_fat_pct", F), ("bmi", F)],
    "_truth": [("athlete_id", S), ("true_vdot", F), ("durability", F), ("drift_rate_per_h", F), ("marathon_gap", F), ("hr_max", F),
               ("hr_rest", F), ("heat_sensitivity", F), ("weekly_km_target", F), ("runs_per_week", I), ("hilliness", F),
               ("has_power", B), ("pb_typo", B), ("pb_typo_field", S)],
}


def schema(name: str) -> pa.Schema:
    return pa.schema(SCHEMAS[name])


def _utc(rows, cols):
    for r in rows:
        for c in cols:
            if isinstance(r.get(c), dt.datetime) and r[c].tzinfo is None:
                r[c] = r[c].replace(tzinfo=dt.timezone.utc)
    return rows


def _table(name, rows):
    sch = schema(name)
    ts_cols = [f.name for f in sch if f.type == TS]
    return pa.Table.from_pylist(_utc(rows, ts_cols), schema=sch)


def _records_table(recs):
    cols = {}
    for f in schema("fit_records"):
        if f.name in ("activity_id", "athlete_id", "start_time"):
            continue
        cols[f.name] = np.concatenate([r[f.name] for r in recs])
    lengths = [len(r["t"]) for r in recs]
    cols["activity_id"] = np.repeat([r["activity_id"] for r in recs], lengths)
    cols["athlete_id"] = np.repeat([r["athlete_id"] for r in recs], lengths)
    starts = np.repeat(np.array([r["start_time"] for r in recs], dtype="datetime64[us]"), lengths)
    arrays = []
    for f in schema("fit_records"):
        if f.name == "start_time":
            arrays.append(pa.array(starts, type=pa.timestamp("us")).cast(TS))
        elif f.type == F:
            v = cols[f.name].astype(float)
            arrays.append(pa.array(v, type=F, mask=~np.isfinite(v)))
        else:
            arrays.append(pa.array(cols[f.name], type=f.type))
    return pa.Table.from_arrays(arrays, schema=schema("fit_records"))


def generate(out: Path, seed: int, athletes: int, with_records: bool = True, truth_out: Path | None = None, log=print) -> dict:
    """Generates `athletes` athletes and writes one Parquet file per table (fit_records: one file per month)."""
    out.mkdir(parents=True, exist_ok=True)
    small = Tables()
    writers: dict[str, pq.ParquetWriter] = {}
    counts = {"fit_records": 0}
    for i in range(athletes):
        tables = Tables()
        generate_athlete(seed, i, tables, with_records=with_records)
        for name in ("athletes", "activities", "fit_sessions", "fit_laps", "events", "sleeps", "hr_metrics", "body_comps", "truth"):
            getattr(small, name).extend(getattr(tables, name))
        if with_records and tables.fit_records:
            by_month: dict[str, list] = {}
            for r in tables.fit_records:
                by_month.setdefault(r["start_time"].strftime("%Y-%m"), []).append(r)
            for month, recs in by_month.items():
                tbl = _records_table(recs)
                if month not in writers:
                    (out / "fit_records").mkdir(exist_ok=True)
                    writers[month] = pq.ParquetWriter(out / "fit_records" / f"fit_records_{month}.parquet", schema("fit_records"), compression="zstd")
                writers[month].write_table(tbl)
                counts["fit_records"] += tbl.num_rows
        if (i + 1) % 10 == 0:
            log(f"{i + 1}/{athletes} athletes, {counts['fit_records']:,} fit_records rows")
    for w in writers.values():
        w.close()
    for name in ("athletes", "activities", "fit_sessions", "fit_laps", "events", "sleeps", "hr_metrics", "body_comps"):
        tbl = _table(name, getattr(small, name))
        pq.write_table(tbl, out / f"{name}.parquet", compression="zstd")
        counts[name] = tbl.num_rows
    truth = _table("_truth", [truth_row(t) for t in small.truth])
    pq.write_table(truth, (truth_out or out) / "_truth.parquet", compression="zstd")
    counts["_truth"] = truth.num_rows
    return counts


__all__ = ["generate", "schema", "SCHEMAS", "START_DATE", "DAYS"]
