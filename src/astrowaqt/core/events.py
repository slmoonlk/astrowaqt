"""Discrete-time search helpers (altitude / azimuth threshold crossings).

Both helpers wrap Skyfield's `find_discrete`: a function of time returning an integer state is sampled every
`step_days`, and each change of state is refined by bisection to about a millisecond. The state functions are
vectorised (one ephemeris call per batch of samples), which is what keeps the searches fast.
"""
from __future__ import annotations

import numpy as np
from skyfield.almanac import find_discrete


def crossings(alt_fn, t0, t1, threshold: float, step_days: float = 1 / 96):
    """Return (times, rising) where alt_fn(t) crosses `threshold` degrees.

    `rising[i]` is True for upward crossings. Samples every `step_days` (15 minutes by default): two crossings
    closer together than one step would be missed, which cannot happen for the Sun at prayer-time thresholds.
    """
    def f(t):
        return (alt_fn(t) > threshold).astype(int)
    f.step_days = step_days
    times, values = find_discrete(t0, t1, f)
    return times, [bool(v) for v in values]


def az_diff(az, target):
    """Signed difference az − target, wrapped to [-180°, 180°); scalars or arrays."""
    return (np.asarray(az) - target + 180.0) % 360.0 - 180.0


def az_crossings(az_fn, t0, t1, target: float, step_days: float = 1 / 288):
    """Times when the azimuth passes `target`.

    The sign of az − target (wrapped to ±180°) also flips where the body passes the OPPOSITE azimuth (the
    difference jumps from +180° to −180° there), so those switch points are dropped: a real crossing has the
    body at the target, not 180° away from it.
    """
    def f(t):
        return (az_diff(az_fn(t), target) > 0).astype(int)
    f.step_days = step_days
    times, values = find_discrete(t0, t1, f)
    if len(times) == 0:
        return times
    keep = np.abs(az_diff(az_fn(times), target)) < 90.0      # one vectorised call for all candidates
    return times[keep]


__all__ = ["crossings", "az_crossings", "az_diff"]
