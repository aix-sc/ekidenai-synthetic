"""Compares a synthetic sample with the real aggregates (calibration/real_aggregates.sql output).

python calibration/compare.py REAL_CSV --athletes 120 --seed 7
The real aggregates file is not part of this repository.
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

from ekidenai_synthetic.generator import Tables, generate_athlete

DEC = [10, 20, 30, 40, 50, 60, 70, 80, 90]


def deciles(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return np.percentile(x, DEC) if len(x) else np.full(9, np.nan)


def synth(n, seed):
    t = Tables()
    for i in range(n):
        generate_athlete(seed, i, t, with_records=True)
    s = pd.DataFrame(t.fit_sessions)
    rec = {r["activity_id"]: (np.nanmean(r["temp_c"]), np.nanmean(r["cadence"])) for r in t.fit_records}
    s["temp"] = s["activity_id"].map(lambda a: rec[a][0])
    s["cad"] = s["activity_id"].map(lambda a: rec[a][1])
    s["start_time"] = pd.to_datetime(s["start_time"])
    out = {}
    s["wk"] = s["start_time"].dt.tz_localize(None).dt.to_period("W-SUN")
    wk = s.groupby(["athlete_id", "wk"]).agg(km=("distance_m", lambda d: d.sum() / 1000), runs=("activity_id", "size"))
    out["volume athlete_median_weekly_km"] = deciles(wk.groupby("athlete_id")["km"].median())
    out["volume athlete_median_runs_per_week"] = deciles(wk.groupby("athlete_id")["runs"].median())
    out["volume athlete_active_weeks"] = deciles(wk.groupby("athlete_id").size())
    for sh in ("continuous", "intervals"):
        g = s[s["shape"] == sh]
        out[f"sessions distance_km shape={sh}"] = deciles(g["distance_m"] / 1000)
        out[f"sessions duration_min shape={sh}"] = deciles(g["duration_s"] / 60)
        out[f"sessions avg_pace_s_per_km shape={sh}"] = deciles(g["avg_pace"])
        out[f"sessions avg_hr shape={sh}"] = deciles(g["avg_hr"])
        out[f"sessions decoupling_pct shape={sh}"] = deciles(g["decoupling"].clip(-30, 30))
    iv = s[s["shape"] == "intervals"]
    out["sessions fade_index_pct shape=intervals"] = deciles(iv["fade_index"])
    out["sessions reps shape=intervals"] = deciles(iv["reps"])
    out["sessions rep_distance_m shape=intervals"] = deciles(iv["rep_distance_m"])
    c40 = s[(s["shape"] == "continuous") & (s["duration_s"] >= 2400) & s["decoupling"].notna()]
    med = c40.groupby("athlete_id")["decoupling"].agg(["median", "size"])
    out["sessions athlete_median_decoupling_continuous_40min"] = deciles(med[med["size"] >= 5]["median"])
    out["temp device_temp_c_runs"] = deciles(s["temp"])
    out["runs avg_cadence_spm"] = deciles(s["cad"])
    h = pd.DataFrame(t.hr_metrics)
    out["daily athlete_median_resting_hr"] = deciles(h.groupby("athlete_id")["resting_hr"].median())
    out["daily athlete_sd_resting_hr"] = deciles(h.groupby("athlete_id")["resting_hr"].std())
    out["daily athlete_median_hrv"] = deciles(h.groupby("athlete_id")["hrv"].median())
    out["daily athlete_median_max_hr"] = deciles(h.groupby("athlete_id")["max_hr"].median())
    sl = pd.DataFrame(t.sleeps)
    out["daily sleep_hours_night"] = deciles(sl["duration_s"] / 3600)
    a = pd.DataFrame(t.athletes)
    for col in ("pb_5k_sec", "pb_10k_sec", "pb_half_sec", "pb_full_sec"):
        out[f"pb {col} missing_share"] = np.array([a[col].isna().mean()])
    shares = {
        "sessions shape=intervals share": (s["shape"] == "intervals").mean(),
        "daily share_of_athletes_with_sleep share": sl["athlete_id"].nunique() / n,
        "events share_of_athletes_with_races share": pd.DataFrame(t.events)["athlete_id"].nunique() / n if t.events else 0,
        "athletes gender=null share": a["gender"].isna().mean(),
    }
    tb = s.copy()
    tb = tb[(tb["shape"] == "continuous") & (tb["duration_s"] >= 2400) & tb["decoupling"].between(-30, 30)]
    tb["bin"] = (np.floor(tb["temp"] / 5) * 5).astype(int)
    bins = tb.groupby("bin")["decoupling"].agg(["median", "size"])
    return out, shares, bins, s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("real")
    p.add_argument("--athletes", type=int, default=120)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    real = pd.read_csv(a.real)
    out, shares, bins, s = synth(a.athletes, a.seed)
    pd.set_option("display.width", 200)
    for k, v in out.items():
        sec, key = k.split(" ", 1)
        r = real[(real.section == sec) & (real.key == key)]
        if key.endswith("missing_share"):
            col = key.split()[0]
            rv = real[(real.section == "pb") & (real.key == col) & (real.stat == "missing_share")].value.to_numpy()
            print(f"{k:60s} real {rv} synth {np.round(v, 3)}")
            continue
        rv = r.set_index("stat").reindex([f"p{d}" for d in DEC]).value.to_numpy()
        print(f"{k}\n  real  {np.round(rv, 1)}\n  synth {np.round(v, 1)}")
    for k, v in shares.items():
        sec, rest = k.split(" ", 1)
        key = rest.rsplit(" ", 1)[0]
        rv = real[(real.section == sec) & (real.key == key) & (real.stat == "share")].value.to_numpy()
        print(f"{k:60s} real {rv} synth {v:.3f}")
    rt = real[(real.section == "temp") & (real.stat == "decoupling_median")]
    print("decoupling by device temp bin (real):", dict(zip(rt.key.str.split("=").str[1], rt.value)))
    print("decoupling by device temp bin (synth):", bins["median"].round(2).to_dict(), bins["size"].to_dict())


if __name__ == "__main__":
    main()
