import hashlib

import numpy as np
import pyarrow.parquet as pq
import pytest

from ekidenai_synthetic import physio
from ekidenai_synthetic.generator import Tables, generate_athlete
from ekidenai_synthetic.writer import SCHEMAS, generate


def test_vdot_round_trip():
    # Daniels: VDOT 50 runs 5 km in about 19:57
    t = physio.race_time(50.0, 5000.0)
    assert 19 * 60 + 40 < t < 20 * 60 + 15
    assert abs(physio.vdot_of(5000.0, t) - 50.0) < 1e-6


def test_speed_at_fraction_matches_oxygen_cost():
    v = physio.speed_at_fraction(45.0, 0.8)
    assert abs(physio.vo2_of_speed(v * 60) - 36.0) < 1e-6


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    generate(d, seed=3, athletes=3, log=lambda *_: None)
    return d


def test_same_seed_same_data(tmp_path, out):
    generate(tmp_path, seed=3, athletes=3, log=lambda *_: None)
    for name in ("activities", "fit_sessions", "_truth"):
        a = pq.read_table(out / f"{name}.parquet").to_pandas().to_csv()
        b = pq.read_table(tmp_path / f"{name}.parquet").to_pandas().to_csv()
        assert hashlib.sha256(a.encode()).hexdigest() == hashlib.sha256(b.encode()).hexdigest()


def test_athlete_does_not_depend_on_how_many_are_generated():
    a, b = Tables(), Tables()
    generate_athlete(3, 1, a, with_records=False)
    for i in range(3):
        generate_athlete(3, i, b, with_records=False)
    one = [r for r in b.fit_sessions if r["athlete_id"] == "S0002"]
    assert [r["distance_m"] for r in a.fit_sessions] == [r["distance_m"] for r in one]


def test_columns_match_schema(out):
    for name, cols in SCHEMAS.items():
        path = out / f"{name}.parquet" if name != "fit_records" else next((out / "fit_records").glob("*.parquet"))
        assert pq.read_schema(path).names == [c for c, _ in cols]


def test_records_are_plausible(out):
    r = pq.read_table(next((out / "fit_records").glob("*.parquet"))).to_pandas()
    assert r["speed"].between(0.5, 8).all()
    assert r["hr"].dropna().between(30, 215).all()
    for _, g in r.groupby("activity_id"):
        assert (np.diff(g["dist_m"].to_numpy()) >= 0).all()
        assert (np.diff(g["t"].to_numpy()) == 1).all()


def test_sessions_agree_with_records(out):
    s = pq.read_table(out / "fit_sessions.parquet").to_pandas().set_index("activity_id")
    r = pq.read_table(out / "fit_records").to_pandas()
    last = r.groupby("activity_id").agg(n=("t", "size"), d=("dist_m", "max"))
    j = last.join(s)
    assert (j["n"] == j["record_count"]).all()
    assert np.allclose(j["d"], j["distance_m"], atol=0.2)


def test_no_identifying_columns():
    banned = {"name", "email", "lat", "lon", "latitude", "longitude", "position_lat", "position_long", "uid"}
    for cols in SCHEMAS.values():
        assert not banned & {c for c, _ in cols}


def test_low_durability_means_more_decoupling():
    t = Tables()
    for i in range(12):
        generate_athlete(5, i, t, with_records=False)
    dec = {}
    for s in t.fit_sessions:
        if s["decoupling"] is not None:
            dec.setdefault(s["athlete_id"], []).append(s["decoupling"])
    med = {a: np.median(v) for a, v in dec.items()}
    dur = {x.athlete_id: x.durability for x in t.truth}
    ids = sorted(med)
    assert np.corrcoef([med[a] for a in ids], [dur[a] for a in ids])[0, 1] < -0.4


def test_athletes_are_active_for_part_of_the_year():
    t = Tables()
    for i in range(20):
        generate_athlete(9, i, t, with_records=False)
    for x in t.truth:
        days = {s["start_time"].date() for s in t.fit_sessions if s["athlete_id"] == x.athlete_id}
        if days:
            assert (max(days) - min(days)).days <= x.active_days + 1
    assert min(x.active_days for x in t.truth) < 140 and max(x.active_days for x in t.truth) > 190


def test_profiles_are_often_incomplete():
    t = Tables()
    for i in range(60):
        generate_athlete(9, i, t, with_records=False)
    assert 0.15 < np.mean([a["gender"] is None for a in t.athletes]) < 0.6
    assert np.mean([a["pb_5k_sec"] is None for a in t.athletes]) > 0.6
