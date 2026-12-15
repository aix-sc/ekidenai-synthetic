"""Generates a synthetic EKIDEN.AI-like dataset of fictional runners.

Every value comes from rules and random draws in this file. No real athlete's data is read or copied.
Each athlete has hidden "true" parameters (written to _truth); everything observable is derived from them,
with noise and some deliberate data-quality problems, so students can try to recover the truth.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

from . import physio

START_DATE = dt.date(2025, 12, 1)
DAYS = 365
# Monthly mean air temperature (°C): Tokyo-like and Bangkok-like
TEMP_JP = [6.0, 7.0, 10.0, 15.0, 19.0, 22.0, 26.0, 27.0, 24.0, 18.0, 13.0, 8.0]
TEMP_TH = [27.0, 28.5, 29.5, 30.5, 30.0, 29.5, 29.0, 29.0, 28.5, 28.5, 28.0, 27.0]
WATCHES = {
    "garmin": (["Forerunner 265", "Forerunner 965", "Forerunner 255", "fenix 7"], 0.74),
    "coros": (["PACE 3", "APEX 2 Pro"], 0.12),
    "polar": (["Pacer Pro", "Vantage V3"], 0.06),
    "suunto": (["Race S", "Suunto 9 Peak"], 0.05),
    "apple": (["Apple Watch"], 0.03),
}
FREQ_LABEL = {2: "1-2", 3: "3-4", 4: "3-4", 5: "5-6", 6: "5-6", 7: "7"}


@dataclass
class Truth:
    athlete_id: str
    gender: str
    birth_year: int
    country: str
    true_vdot: float
    durability: float
    drift_rate_per_h: float
    marathon_gap: float
    hr_max: float
    hr_rest: float
    heat_sensitivity: float
    weekly_km: float
    runs_per_week: int
    hilliness: float
    cadence_offset: float
    watch: str
    product: str
    has_power: bool
    morning_runner: bool
    hrv_base: float
    weight_kg: float
    height_cm: float
    pb_typo: bool = False
    pb_typo_field: str | None = None


@dataclass
class Tables:
    athletes: list = field(default_factory=list)
    activities: list = field(default_factory=list)
    fit_sessions: list = field(default_factory=list)
    fit_laps: list = field(default_factory=list)
    fit_records: list = field(default_factory=list)  # list of dict of numpy columns (one per run)
    events: list = field(default_factory=list)
    sleeps: list = field(default_factory=list)
    hr_metrics: list = field(default_factory=list)
    body_comps: list = field(default_factory=list)
    truth: list = field(default_factory=list)


def _athlete_rng(seed: int, index: int) -> np.random.Generator:
    # One independent stream per athlete: athlete i is the same whether 20 or 200 athletes are generated.
    return np.random.default_rng(np.random.SeedSequence([seed, index]))


def draw_truth(rng: np.random.Generator, index: int) -> Truth:
    gender = "male" if rng.random() < 0.76 else "female"
    age = int(np.clip(rng.normal(43, 10), 20, 72))
    country = rng.choice(["JP", "TH", "ID", "US"], p=[0.88, 0.07, 0.03, 0.02])
    vdot = float(np.clip(rng.normal(43 if gender == "male" else 39, 6.5) - 0.12 * max(0, age - 45), 27, 68))
    runs = int(np.clip(round(rng.normal(4.2, 1.2)), 2, 7))
    weekly = float(np.clip(np.exp(rng.normal(np.log(18 + 1.6 * (vdot - 30) + 3 * runs), 0.25)), 8, 130))
    # Durability (z-score) is partly explained by training volume, partly individual
    durability = float(0.45 * (np.log(weekly) - np.log(40)) / 0.5 + np.sqrt(1 - 0.45**2) * rng.normal())
    drift = float(np.clip(0.045 - 0.016 * durability + rng.normal(0, 0.006), 0.004, 0.11))
    gap = float(np.clip(0.045 - 0.032 * durability + rng.normal(0, 0.018), -0.03, 0.30))
    hr_max = float(np.clip(208 - 0.7 * age + rng.normal(0, 7), 155, 205))
    hr_rest = float(np.clip(rng.normal(60 - 0.35 * (vdot - 42), 5.5), 38, 80))
    watch = rng.choice(list(WATCHES), p=[w[1] for w in WATCHES.values()])
    height = float(rng.normal(171, 6) if gender == "male" else rng.normal(158, 5.5))
    bmi = float(np.clip(rng.normal(22.6 - 0.08 * (vdot - 42), 1.6), 17.5, 30))
    return Truth(
        athlete_id=f"S{index + 1:04d}", gender=gender, birth_year=2026 - age, country=str(country),
        true_vdot=round(vdot, 2), durability=round(durability, 3), drift_rate_per_h=round(drift, 4),
        marathon_gap=round(gap, 4), hr_max=round(hr_max, 1), hr_rest=round(hr_rest, 1),
        heat_sensitivity=round(float(np.clip(rng.normal(0.65, 0.25), 0.1, 1.4)), 3),
        weekly_km=round(weekly, 1), runs_per_week=runs, hilliness=float(rng.beta(2, 4)),
        cadence_offset=float(rng.normal(0, 6)), watch=str(watch),
        product=str(rng.choice(WATCHES[str(watch)][0])), has_power=bool(rng.random() < 0.3),
        morning_runner=bool(rng.random() < 0.62), hrv_base=float(np.clip(rng.normal(55 + 0.6 * (vdot - 42), 12), 20, 110)),
        weight_kg=round(bmi * (height / 100) ** 2, 1), height_cm=round(height, 1),
    )


def race_seconds(t: Truth, event: str, rng: np.random.Generator, air_c: float) -> float:
    """Actual finishing time: VDOT prediction, slowed for long races by low durability and heat, plus race-day noise."""
    d = physio.RACE_DISTANCES[event]
    base = float(physio.race_time(t.true_vdot, d))
    share = {"5000M": 0.0, "10000M": 0.15, "HALF_MARATHON": 0.45, "FULL_MARATHON": 1.0}[event]
    heat = 0.004 * max(0.0, air_c - 12) * (0.3 + share)
    return base * float(np.exp(share * t.marathon_gap + heat + rng.normal(0, 0.015)))


# ---------------------------------------------------------------- per-second streams


def _smooth_noise(rng, n, sd, phi=0.97):
    e = rng.normal(0, sd * np.sqrt(1 - phi**2), n)
    return lfilter([1.0], [1.0, -phi], e)


def _segment(rng, distance, speed, shape_k=0.0):
    """Seconds of running for one segment at an average speed; shape_k > 0 slows towards the end."""
    n = max(int(round(distance / speed)), 5)
    tau = np.linspace(0, 1, n)
    v = speed * (1 + shape_k / 3 - shape_k * tau**2)
    return v, distance


def build_run(t: Truth, rng: np.random.Generator, kind: str, plan: dict, air_c: float, sleep_debt_h: float):
    """Returns per-second arrays and lap/rep structure for one run."""
    vdot = t.true_vdot
    easy = float(physio.speed_at_fraction(vdot, 0.66))
    segs = []  # (distance, effort_speed, lap_intensity, shape_k)
    if kind == "interval":
        segs.append((2000.0, easy, "warmup", 0.0))
        rep_v = float(physio.speed_at_fraction(vdot, 0.98 if plan["rep_m"] >= 1000 else 1.04))
        # Reps slow down through the session; less durable athletes fade more
        fade_per_rep = max(-0.002, 0.004 - 0.003 * t.durability + rng.normal(0, 0.005))
        for r in range(plan["reps"]):
            segs.append((float(plan["rep_m"]), rep_v * (1 - fade_per_rep * r), "active", 0.0))
            if r < plan["reps"] - 1:
                segs.append((plan["rec_s"] * easy * 0.8, easy * 0.8, "rest", 0.0))
        segs.append((1500.0, easy, "cooldown", 0.0))
    elif kind == "tempo":
        segs.append((2000.0, easy, "warmup", 0.0))
        segs.append((plan["km"] * 1000.0, float(physio.speed_at_fraction(vdot, 0.86)), "active", 0.0))
        segs.append((1500.0, easy, "cooldown", 0.0))
    elif kind == "race":
        d = physio.RACE_DISTANCES[plan["event"]] * float(rng.uniform(1.004, 1.015))  # watch distance runs long
        secs = plan["result_s"]
        k = max(0.0, t.marathon_gap) * 1.3 if plan["event"] in ("HALF_MARATHON", "FULL_MARATHON") else 0.0
        segs.append((d, d / secs, "active", k))
    else:
        frac = 0.70 if kind == "long" else 0.66
        segs.append((plan["km"] * 1000.0, float(physio.speed_at_fraction(vdot, frac)) * float(rng.normal(1, 0.03)), "active", 0.0))

    speed_parts, effort_parts, lap_marks = [], [], []
    for dist, v, intensity, k in segs:
        sv, _ = _segment(rng, dist, v, k)
        speed_parts.append(sv)
        effort_parts.append(np.full(len(sv), v))
        lap_marks.append((len(sv), dist, intensity))
    v_eff = np.concatenate(effort_parts)
    n = len(v_eff)
    speed = np.concatenate(speed_parts) * (1 + _smooth_noise(rng, n, 0.025))

    # Terrain: smooth altitude over distance; races are flatter
    hill = t.hilliness * (0.3 if kind == "race" else 1.0)
    dist_guess = np.cumsum(speed)
    knots = np.arange(0, dist_guess[-1] + 400, 200.0)
    alt_knots = 30 + np.cumsum(rng.normal(0, 9.0 * hill + 0.5, len(knots)))
    alt = np.interp(dist_guess, knots, alt_knots)
    grade = np.gradient(alt) / np.maximum(speed, 0.5) * 100
    grade = np.clip(np.convolve(grade, np.ones(15) / 15, mode="same"), -12, 12)
    speed = np.clip(speed * (1 - 0.033 * grade), 0.8, 7.5)

    # Rescale each segment so its distance is exact
    ends = np.cumsum([m[0] for m in lap_marks])
    starts = np.concatenate([[0], ends[:-1]])
    for (s, e), (_, dist, _) in zip(zip(starts, ends), lap_marks):
        speed[s:e] *= dist / speed[s:e].sum()
    dist_m = np.cumsum(speed)
    alt = np.interp(dist_m, knots, alt_knots)

    # Heart rate: steady state from effort, drift over time (durability), heat, poor sleep, lag, noise
    hours = np.arange(n) / 3600.0
    steady = t.hr_rest + physio.hrr_fraction(v_eff, vdot) * (t.hr_max - t.hr_rest)
    # Drift varies from run to run and is larger on warm days (heat is a confounder of durability)
    drift = max(0.0, t.drift_rate_per_h * rng.normal(1, 0.4) + 0.0015 * max(0.0, air_c - 15) + 0.004 * max(0.0, sleep_debt_h))
    steady = steady * (1 + drift * hours)
    steady += t.heat_sensitivity * max(0.0, air_c - 15) + 1.5 * max(0.0, sleep_debt_h)
    steady += rng.normal(0, 2.0)  # day-to-day form
    # First-order lag (time constant 25 s), starting from a warm-up heart rate
    a = 1 / 25.0
    hr, _ = lfilter([a], [1.0, -(1 - a)], steady, zi=[(1 - a) * (t.hr_rest + 25)])
    hr = np.minimum(hr + rng.normal(0, 1.5, n), t.hr_max + 2)

    cadence = 158 + 11 * (speed - 2.8) + t.cadence_offset + rng.normal(0, 2.5, n)
    cadence = np.clip(cadence, 130, 205)
    # Device temperature: starts near air temperature and warms on the wrist
    temp = air_c + 2 + 4 * (1 - np.exp(-np.arange(n) / 600.0)) + rng.normal(0, 0.3, n)
    power = None
    if t.has_power:
        power = t.weight_kg * speed * (1.02 + 0.098 * grade) + rng.normal(0, 6, n)
        power = np.clip(power, 0, None)

    # Deliberate data-quality problems for cleaning exercises
    if rng.random() < 0.04:  # optical sensor locks onto cadence
        s = int(rng.integers(0, max(1, n - 300)))
        e = min(n, s + int(rng.integers(60, 300)))
        hr[s:e] = cadence[s:e] + rng.normal(0, 1, e - s)
    if rng.random() < 0.03:  # heart-rate dropout
        s = int(rng.integers(0, max(1, n - 200)))
        hr[s : s + int(rng.integers(20, 150))] = np.nan

    rec = {
        "t": np.arange(n, dtype=np.int64), "dist_m": np.round(dist_m, 1), "speed": np.round(speed, 3),
        "hr": np.round(hr), "cadence": np.round(cadence), "alt_m": np.round(alt, 1),
        "power_w": np.round(power) if power is not None else np.full(n, np.nan),
        "temp_c": np.round(temp, 1), "grade_pct": np.round(grade, 1),
    }
    return rec, lap_marks


# ---------------------------------------------------------------- summaries (same definitions as packages/core)


def summarise(rec: dict, lap_marks: list, kind: str):
    n = len(rec["t"])
    ends = np.cumsum([m[0] for m in lap_marks])
    starts = np.concatenate([[0], ends[:-1]])
    laps = []
    if kind == "interval":
        step = 0
        for (s, e), (_, _, intensity) in zip(zip(starts, ends), lap_marks):
            laps.append((int(s), int(e), intensity, "manual", step))
            step += 1
    else:  # auto lap every 1 km
        km = np.searchsorted(rec["dist_m"], np.arange(1000, rec["dist_m"][-1], 1000.0))
        cuts = [0] + [int(k) + 1 for k in km] + [n]
        for s, e in zip(cuts[:-1], cuts[1:]):
            if e > s:
                laps.append((s, e, "active", "distance", None))
    lap_rows = []
    for i, (s, e, intensity, trigger, step) in enumerate(laps):
        d0 = rec["dist_m"][s - 1] if s > 0 else 0.0
        dist = float(rec["dist_m"][e - 1] - d0)
        dur = float(e - s)
        lap_rows.append({
            "lap_index": i, "start_sec": float(s), "end_sec": float(e), "distance_m": round(dist, 1), "duration_s": dur,
            "avg_pace": round(dur / dist * 1000, 1) if dist > 0 else None,
            "avg_hr": round(float(np.nanmean(rec["hr"][s:e])), 1) if np.isfinite(rec["hr"][s:e]).any() else None,
            "trigger": trigger, "step_index": step, "intensity": intensity,
        })
    dist = float(rec["dist_m"][-1])
    hr = rec["hr"]
    avg_hr = float(np.nanmean(hr)) if np.isfinite(hr).any() else None
    s = {"distance_m": round(dist, 1), "duration_s": float(n), "avg_pace": round(n / dist * 1000, 1),
         "avg_hr": round(avg_hr, 1) if avg_hr else None, "record_count": n, "pause_count": 0,
         "efficiency_factor": round(dist / n * 60 / avg_hr, 4) if avg_hr else None,
         "shape": "intervals" if kind == "interval" else "continuous", "segment_basis": "laps",
         "reps": None, "rep_distance_m": None, "rep_duration_s": None, "recovery_duration_s": None, "rep_pace": None,
         "fade_index": None, "decoupling": None}
    if kind == "interval":
        reps = [r for r in lap_rows if r["intensity"] == "active"]
        rests = [r for r in lap_rows if r["intensity"] == "rest"]
        paces = np.array([r["avg_pace"] for r in reps])
        s.update(reps=len(reps), rep_distance_m=float(np.median([r["distance_m"] for r in reps])),
                 rep_duration_s=round(float(np.mean([r["duration_s"] for r in reps])), 1),
                 recovery_duration_s=round(float(np.mean([r["duration_s"] for r in rests])), 1) if rests else None,
                 rep_pace=round(float(paces.mean()), 1))
        if len(reps) >= 3:
            k = max(1, len(reps) // 3)
            s["fade_index"] = round(float((paces[-k:].mean() - paces[:k].mean()) / paces[:k].mean() * 100), 2)
    elif n >= 1200:
        half = n // 2
        ef = []
        for a, b in ((0, half), (half, n)):
            ok = np.isfinite(hr[a:b])
            ef.append(rec["speed"][a:b][ok].mean() / hr[a:b][ok].mean() if ok.any() else np.nan)
        if np.all(np.isfinite(ef)):
            s["decoupling"] = round(float((ef[0] - ef[1]) / ef[0] * 100), 2)
    return s, lap_rows


# ---------------------------------------------------------------- one athlete


def _air_temp(t: Truth, day: dt.date, morning: bool, rng) -> float:
    table = TEMP_TH if t.country == "TH" or t.country == "ID" else TEMP_JP
    return float(table[day.month - 1] + (-3.0 if morning else 1.0) + rng.normal(0, 2.5))


def _plan_races(t: Truth, rng):
    """3-6 races a year; marathoners race in the cool season."""
    races = []
    marathoner = rng.random() < 0.6
    n = int(rng.integers(3, 7))
    for _ in range(n):
        if marathoner and rng.random() < 0.4:
            ev = "FULL_MARATHON" if rng.random() < 0.6 else "HALF_MARATHON"
            month_days = [d for d in range(DAYS) if (START_DATE + dt.timedelta(d)).month in (12, 1, 2, 3, 11)]
        else:
            ev = rng.choice(["5000M", "10000M", "HALF_MARATHON"], p=[0.45, 0.35, 0.2])
            month_days = list(range(DAYS))
        day = int(rng.choice(month_days))
        day += (6 - (START_DATE + dt.timedelta(day)).weekday()) % 7  # move to a Sunday
        if day < DAYS and all(abs(day - r[0]) > 20 for r in races):
            races.append((day, str(ev)))
    return sorted(races), marathoner


def generate_athlete(seed: int, index: int, tables: Tables, with_records: bool = True) -> None:
    rng = _athlete_rng(seed, index)
    t = draw_truth(rng, index)
    aid = t.athlete_id
    tz = 7 if t.country in ("TH", "ID") else (-8 if t.country == "US" else 9)
    races, marathoner = _plan_races(t, rng)
    race_days = {d: ev for d, ev in races}
    breaks = set()
    for _ in range(int(rng.integers(0, 3))):  # injuries or busy weeks
        s = int(rng.integers(0, DAYS))
        breaks.update(range(s, s + int(rng.integers(7, 29))))
    run_no = 0
    best = {}
    load = []  # daily training minutes, for fatigue
    sleep_debt = 0.0
    weight = t.weight_kg

    for day in range(DAYS):
        date = START_DATE + dt.timedelta(day)
        wd = date.weekday()
        # ---- sleep (night before) and morning metrics
        has_sleep = rng.random() < (0.85 if t.watch == "garmin" else 0.6)
        recent = sum(load[-3:]) / 3 if load else 0.0
        sleep_h = float(np.clip(rng.normal(6.7 - (0.4 if wd < 5 else -0.3), 0.75), 3.5, 10))
        sleep_debt = 0.7 * sleep_debt + max(0.0, 7 - sleep_h) * 0.5
        if has_sleep:
            dur = sleep_h * 3600
            deep, rem, awake = [float(np.clip(rng.normal(m, 0.04), 0.03, 0.4)) for m in (0.17, 0.22, 0.06)]
            end_local = dt.datetime.combine(date, dt.time(6, 0)) + dt.timedelta(minutes=float(rng.normal(0, 40)))
            tables.sleeps.append({
                "record_id": f"{aid}-SL{day:03d}", "athlete_id": aid, "source": t.watch,
                "measured_at": end_local - dt.timedelta(hours=tz), "date_local": date,
                "duration_s": round(dur), "unmeasurable_s": 0.0, "deep_s": round(dur * deep), "rem_s": round(dur * rem),
                "awake_s": round(dur * awake), "light_s": round(dur * (1 - deep - rem - awake)),
                "quality": round(float(np.clip(50 + 8 * (sleep_h - 6) - 0.1 * recent + rng.normal(0, 8), 5, 100))),
                "nap": False, "duplicated": False,
            })
        if t.watch in ("garmin", "coros", "polar") and rng.random() < 0.9:
            rhr = t.hr_rest + 0.05 * recent + 1.2 * sleep_debt + rng.normal(0, 1.8)
            tables.hr_metrics.append({
                "record_id": f"{aid}-HR{day:03d}", "athlete_id": aid, "source": t.watch,
                "measured_at": dt.datetime.combine(date, dt.time(7, 0)) - dt.timedelta(hours=tz),
                "resting_hr": round(rhr), "max_hr": round(t.hr_max), "hr_reserve": round(t.hr_max - rhr),
                "hrv": round(float(t.hrv_base - 0.12 * recent - 3 * sleep_debt + rng.normal(0, 5)), 1),
                "threshold_hr": round(t.hr_rest + 0.88 * (t.hr_max - t.hr_rest)),
            })
        if index % 3 == 0 and wd == 6:
            weight += rng.normal(-0.01, 0.25)
            tables.body_comps.append({
                "record_id": f"{aid}-BC{day:03d}", "athlete_id": aid, "source": "scale",
                "measured_at": dt.datetime.combine(date, dt.time(7, 30)) - dt.timedelta(hours=tz),
                "weight_g": round(weight * 1000), "body_fat_pct": round(float(np.clip(rng.normal(19 if t.gender == "male" else 26, 1), 6, 40)), 1),
                "bmi": round(weight / (t.height_cm / 100) ** 2, 1), "muscle_mass_g": None, "bone_mass_g": None, "body_water_pct": None,
            })

        # ---- what to run today
        kind, plan = None, {}
        week_factor = 0.6 if any(0 < r - day <= 7 for r in race_days) else 1.0
        days_run = {2: (2, 6), 3: (1, 3, 6), 4: (1, 3, 4, 6), 5: (0, 1, 3, 4, 6), 6: (0, 1, 2, 3, 4, 6), 7: tuple(range(7))}[t.runs_per_week]
        if day in race_days:
            kind = "race"
        elif day not in breaks and wd in days_run and rng.random() < 0.9:
            w = t.weekly_km * week_factor
            if wd == 6:
                kind, plan = "long", {"km": float(np.clip(0.3 * w, 8, 32) * rng.normal(1, 0.08))}
            elif wd == 1 and t.runs_per_week >= 4:
                rep_m = int(rng.choice([400, 800, 1000, 1000, 1600]))
                kind, plan = "interval", {"rep_m": rep_m, "reps": int(np.clip(round(6000 / rep_m * rng.normal(1, 0.2)), 3, 16)),
                                          "rec_s": int(rng.choice([60, 90, 120]))}
            elif wd == 3 and t.runs_per_week >= 5:
                kind, plan = "tempo", {"km": float(np.clip(0.12 * w, 3, 12))}
            else:
                n_quality = int(t.runs_per_week >= 4) + int(t.runs_per_week >= 5)
                n_easy = max(1, t.runs_per_week - 1 - n_quality)
                easy_km = (0.7 * w - 9.0 * n_quality) / n_easy
                kind, plan = "easy", {"km": float(np.clip(easy_km * rng.normal(1, 0.15), 3, 14))}
        if kind is None:
            load.append(0.0)
            if rng.random() < 0.08:  # occasional cross-training without a FIT file
                start = dt.datetime.combine(date, dt.time(18, 0)) - dt.timedelta(hours=tz)
                typ = str(rng.choice(["Ride", "Walk", "WeightTraining"]))
                tables.activities.append(_activity_row(aid, f"{aid}-X{day:03d}", t, typ, start, None, None, kind=None, rng=rng, sleep_h=sleep_h))
            continue

        morning = t.morning_runner if kind != "race" else True
        air = _air_temp(t, date, morning, rng)
        if kind == "race":
            plan = {"event": race_days[day], "result_s": race_seconds(t, race_days[day], rng, air)}
        rec, marks = build_run(t, rng, kind, plan, air, sleep_debt)
        sess, laps = summarise(rec, marks, kind)
        run_no += 1
        act_id = f"{aid}-{run_no:04d}"
        local = dt.datetime.combine(date, dt.time(7 if kind == "race" else (6 if morning else 18), 0)) + dt.timedelta(minutes=float(rng.normal(20, 20)))
        start = local - dt.timedelta(hours=tz)
        load.append(sess["duration_s"] / 60 * (1.6 if kind in ("interval", "tempo", "race") else 1.0))

        menu = {"easy": ("jog", "Easy run"), "long": ("long_run", "Long run"), "tempo": ("tempo", "Tempo run"),
                "interval": ("interval", f"Intervals {plan.get('rep_m')} m x {plan.get('reps')}"),
                "race": ("race", f"Race {plan.get('event')}")}[kind]
        tables.fit_sessions.append({
            "activity_id": act_id, "athlete_id": aid, "start_time": start, "start_time_local": local.isoformat(timespec="seconds"),
            "utc_offset_min": tz * 60, "sport": "running", "sub_sport": "generic", "manufacturer": t.watch, "product": t.product,
            "menu_id": menu[0], "menu_label": menu[1], "fingerprint": None, **sess,
        })
        for lap in laps:
            tables.fit_laps.append({"activity_id": act_id, "athlete_id": aid, "start_time": start, **lap})
        if with_records:
            rec["activity_id"], rec["athlete_id"], rec["start_time"] = act_id, aid, start
            tables.fit_records.append(rec)
        tables.activities.append(_activity_row(aid, act_id, t, "Run", start, sess, rec, kind, rng, sleep_h, air))
        if kind == "race":
            ev = plan["event"]
            tables.events.append({
                "record_id": f"{aid}-EV{day:03d}", "athlete_id": aid, "type": "race", "owner": "athlete",
                "start_at": start, "end_at": start + dt.timedelta(seconds=sess["duration_s"]), "distance": ev,
                "distance_m": physio.RACE_DISTANCES[ev], "target_sec": round(plan["result_s"] * rng.normal(0.98, 0.02)),
                "result": "finished", "is_main_event": ev == "FULL_MARATHON", "common_race_id": None, "activity_id": act_id,
            })
            best[ev] = min(best.get(ev, 1e9), sess["duration_s"])

    tables.athletes.append(_athlete_row(t, rng, best, marathoner))
    tables.truth.append(t)


def _activity_row(aid, act_id, t, typ, start, sess, rec, kind, rng, sleep_h, air=None):
    if sess is None:  # cross-training
        dur = float(rng.uniform(1800, 5400))
        return {"activity_id": act_id, "athlete_id": aid, "source": t.watch, "type": typ, "start_time": start,
                "distance_m": round(dur * (6.0 if typ == "Ride" else 1.3), 1) if typ != "WeightTraining" else None,
                "elapsed_s": dur, "moving_s": dur, "avg_speed": None, "max_speed": None, "avg_cadence": None,
                "avg_hr": round(float(t.hr_rest + 0.45 * (t.hr_max - t.hr_rest) + rng.normal(0, 5))), "max_hr": None,
                "elev_high_m": None, "elev_low_m": None, "calories": round(dur / 60 * 7), "vdot_intensity": None, "hr_tss": None,
                "is_hard_workout": False, "is_long_run": False, "perceived_effort": int(np.clip(round(rng.normal(3, 1)), 1, 10)),
                "mood": int(np.clip(round(rng.normal(3.5, 0.8)), 1, 5)), "manual_uploaded": False, "is_backfill": False,
                "duplicated": False, "has_file": False, "file_type": None, "event_id": None, "created_at": start, "updated_at": start}
    base_effort = {"easy": 3, "long": 5, "tempo": 7, "interval": 8, "race": 9}[kind]
    effort = base_effort + 0.08 * max(0.0, air - 20) + 0.4 * max(0.0, 6.5 - sleep_h) + rng.normal(0, 0.8)
    hr = rec["hr"]
    frac = (np.nanmean(hr) - t.hr_rest) / (t.hr_max - t.hr_rest) if np.isfinite(hr).any() else 0.6
    end = start + dt.timedelta(seconds=sess["duration_s"])
    return {
        "activity_id": act_id, "athlete_id": aid, "source": t.watch, "type": "Run", "start_time": start,
        "distance_m": sess["distance_m"], "elapsed_s": sess["duration_s"] + float(rng.integers(0, 120)), "moving_s": sess["duration_s"],
        "avg_speed": round(sess["distance_m"] / sess["duration_s"], 3), "max_speed": round(float(np.max(rec["speed"])), 3),
        "avg_cadence": round(float(np.mean(rec["cadence"])), 1), "avg_hr": sess["avg_hr"],
        "max_hr": float(np.nanmax(hr)) if np.isfinite(hr).any() else None,
        "elev_high_m": float(np.max(rec["alt_m"])), "elev_low_m": float(np.min(rec["alt_m"])),
        "calories": round(t.weight_kg * sess["distance_m"] / 1000 * 1.03),
        "vdot_intensity": {"easy": "E", "long": "E", "tempo": "T", "interval": "I", "race": "R"}[kind],
        "hr_tss": round(float(sess["duration_s"] / 3600 * 100 * (frac / 0.88) ** 2), 1),
        "is_hard_workout": kind in ("tempo", "interval", "race"), "is_long_run": kind == "long",
        "perceived_effort": int(np.clip(round(effort), 1, 10)),
        "mood": int(np.clip(round(3.6 + 0.3 * (sleep_h - 6.7) - 0.15 * (effort - 5) + rng.normal(0, 0.7)), 1, 5)),
        "manual_uploaded": t.watch != "garmin", "is_backfill": False, "duplicated": False, "has_file": True, "file_type": "fit",
        "event_id": None, "created_at": end + dt.timedelta(minutes=5), "updated_at": end + dt.timedelta(minutes=5),
    }


def _athlete_row(t: Truth, rng, best: dict, marathoner: bool) -> dict:
    """Self-reported profile: personal bests are older or newer than this year's races, some missing, some mistyped."""
    pbs = {}
    for col, ev, p_missing in (("pb_5k_sec", "5000M", 0.35), ("pb_10k_sec", "10000M", 0.35),
                               ("pb_half_sec", "HALF_MARATHON", 0.4), ("pb_full_sec", "FULL_MARATHON", 0.15 if marathoner else 0.85)):
        if rng.random() < p_missing:
            pbs[col] = None
            continue
        model = race_seconds(t, ev, rng, 10.0) * float(rng.uniform(0.97, 1.03))
        pbs[col] = round(min(model, best.get(ev, 1e9)))
    filled = [k for k, v in pbs.items() if v]
    if filled and rng.random() < 0.05:  # typing error: minutes:seconds entered as hours:minutes
        k = str(rng.choice(filled))
        pbs[k] = pbs[k] * 60
        t.pb_typo, t.pb_typo_field = True, k
    goals = []
    if marathoner:
        goals.append({"event": "FULL_MARATHON", "record_sec": round(race_seconds(t, "FULL_MARATHON", rng, 10.0) * 0.96)})
    if rng.random() < 0.5:
        goals.append({"event": "HALF_MARATHON", "record_sec": round(race_seconds(t, "HALF_MARATHON", rng, 10.0) * 0.97)})
    past = []
    if marathoner:
        for y in sorted(rng.choice([2021, 2022, 2023, 2024, 2025], size=int(rng.integers(0, 4)), replace=False)):
            past.append({"year": int(y), "record_sec": round(race_seconds(t, "FULL_MARATHON", rng, 10.0) * float(rng.uniform(0.98, 1.08)))})
    signed = dt.datetime(2024, 1, 1) + dt.timedelta(days=int(rng.integers(0, 600)))
    return {
        "athlete_id": t.athlete_id, "user_type": "athlete", "gender": t.gender, "birth_year": t.birth_year,
        "height_cm": t.height_cm, "weight_kg": t.weight_kg, "body_fat_pct": None, "country": t.country,
        "watch_manufacturer": t.watch, "training_frequency": FREQ_LABEL[t.runs_per_week], **pbs,
        "goals": goals, "past_races": past, "signed_up_at": signed, "updated_at": dt.datetime(2026, 11, 30),
    }


def truth_row(t: Truth) -> dict:
    return {
        "athlete_id": t.athlete_id, "true_vdot": t.true_vdot, "durability": t.durability, "drift_rate_per_h": t.drift_rate_per_h,
        "marathon_gap": t.marathon_gap, "hr_max": t.hr_max, "hr_rest": t.hr_rest, "heat_sensitivity": t.heat_sensitivity,
        "weekly_km_target": t.weekly_km, "runs_per_week": t.runs_per_week, "hilliness": round(t.hilliness, 3),
        "has_power": t.has_power, "pb_typo": t.pb_typo, "pb_typo_field": t.pb_typo_field,
    }
