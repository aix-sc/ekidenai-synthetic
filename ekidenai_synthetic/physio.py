"""Running physiology used by the generator (Daniels & Gilbert VDOT formulas). Pure functions, no randomness."""

from __future__ import annotations

import numpy as np

RACE_DISTANCES = {"5000M": 5000.0, "10000M": 10000.0, "HALF_MARATHON": 21097.5, "FULL_MARATHON": 42195.0}


def vo2_of_speed(v_m_per_min):
    """Oxygen cost (ml/kg/min) of running at v metres per minute."""
    v = np.asarray(v_m_per_min, dtype=float)
    return -4.60 + 0.182258 * v + 0.000104 * v * v


def pct_vo2max(t_min):
    """Fraction of VO2max that can be held for t minutes."""
    t = np.asarray(t_min, dtype=float)
    return 0.8 + 0.1894393 * np.exp(-0.012778 * t) + 0.2989558 * np.exp(-0.1932605 * t)


def vdot_of(distance_m, time_s):
    """VDOT of a race result."""
    t = np.asarray(time_s, dtype=float) / 60.0
    return vo2_of_speed(np.asarray(distance_m, dtype=float) / t) / pct_vo2max(t)


def race_time(vdot, distance_m):
    """Race time (s) that VDOT predicts for a distance, by bisection (works on arrays)."""
    vdot = np.asarray(vdot, dtype=float)
    lo = np.full_like(vdot, 60.0)
    hi = np.full_like(vdot, 60.0 * 60 * 10)
    for _ in range(60):
        mid = (lo + hi) / 2
        faster = vdot_of(distance_m, mid) > vdot  # mid is faster than this VDOT can run
        lo = np.where(faster, mid, lo)
        hi = np.where(faster, hi, mid)
    return (lo + hi) / 2


def speed_at_fraction(vdot, fraction):
    """Speed (m/s) whose oxygen cost is `fraction` of VDOT."""
    target = np.asarray(fraction, dtype=float) * np.asarray(vdot, dtype=float)
    a, b, c = 0.000104, 0.182258, -4.60 - target
    v_m_min = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return v_m_min / 60.0


def hrr_fraction(speed_ms, vdot):
    """Fraction of heart-rate reserve at a speed (%HRR is taken equal to %VO2 reserve)."""
    vo2 = vo2_of_speed(np.asarray(speed_ms, dtype=float) * 60.0)
    return np.clip((vo2 - 3.5) / (np.asarray(vdot, dtype=float) - 3.5), 0.05, 1.05)
