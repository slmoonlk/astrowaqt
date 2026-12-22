"""Sun: topocentric position, rise/transit/set, altitude curve.

Every function takes `bodies`, the (earth, sun, moon) tuple from :meth:`EphemerisManager.bodies`, and an
:class:`Observer`. Positions are apparent (light time, aberration, deflection) and topocentric.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from skyfield import almanac
from skyfield.units import Distance

from .observer import Observer
from .timescale import ts

SUN_RADIUS_KM = 695_700.0
AU_KM = Distance(au=1.0).km


@dataclass(frozen=True)
class Position:
    """Apparent topocentric position of a body (also used for the Moon)."""
    alt: float      # geometric topocentric altitude, degrees
    az: float       # degrees clockwise from north
    distance_km: float


def sun_position(bodies, obs: Observer, t) -> Position:
    """The Sun's airless altitude, azimuth and distance at one instant."""
    earth, sun, _ = bodies
    app = obs.vantage(earth).at(t).observe(sun).apparent()
    alt, az, dist = app.altaz()
    return Position(float(alt.degrees), float(az.degrees), float(dist.km))


def sun_alt_fn(bodies, obs: Observer, refracted: bool = False):
    """Sun altitude as a function of time. `refracted` adds atmospheric refraction for the observer's temperature
    and pressure (the Sun where it is seen, e.g. for the shadow-length condition of Asr); otherwise airless.

    The returned function accepts a scalar or an array Time and returns degrees (an array for an array Time),
    so it can be handed to Skyfield's vectorised searches.
    """
    earth, sun, _ = bodies
    v = obs.vantage(earth)                    # built once, not per call: a search calls `f` many times

    def f(t):
        alt = v.at(t).observe(sun).apparent().altaz()[0].degrees
        return refract_deg(alt, obs.temperature_c, obs.pressure_hpa) if refracted else alt
    return f


def sun_az_fn(bodies, obs: Observer):
    """Sun azimuth (degrees from north) as a function of time; vectorised like :func:`sun_alt_fn`."""
    earth, sun, _ = bodies
    v = obs.vantage(earth)

    def f(t):
        return v.at(t).observe(sun).apparent().altaz()[1].degrees
    return f


def sun_dec_deg(bodies, obs: Observer, t) -> float:
    """The Sun's apparent topocentric declination (equator and equinox of date), degrees."""
    earth, sun, _ = bodies
    return float(obs.vantage(earth).at(t).observe(sun).apparent().radec(epoch="date")[1].degrees)


def sun_semidiameter_deg(distance_km: float) -> float:
    """Apparent radius of the Sun's disc seen from `distance_km`."""
    return math.degrees(math.asin(SUN_RADIUS_KM / distance_km))


REFRACTION_BOTTOM = -1.0     # degrees, apparent: Bennett's formula is used down to here (as Skyfield does) ...
REFRACTION_FADE = 1.0        # ... and its value there fades to nothing over this many degrees below


def bennett_deg(apparent_deg, temperature_c: float, pressure_hpa: float):
    """Refraction in degrees for an apparent (seen) altitude: Bennett's formula with the pressure and temperature
    factor, Skyfield's `earthlib.refraction` without its cut-off. Below `REFRACTION_BOTTOM` the value at the bottom
    fades linearly to zero over `REFRACTION_FADE`, so seen altitude stays a continuous, rising function of the
    airless one (refraction there is not observable anyway: the Sun is below the visible horizon). Works on
    arrays."""
    h = np.maximum(np.asarray(apparent_deg, dtype=float), REFRACTION_BOTTOM)
    r = 0.016667 / np.tan(np.radians(h + 7.31 / (h + 4.4))) * (0.28 * pressure_hpa / (temperature_c + 273.0))
    fade = np.clip((np.asarray(apparent_deg, dtype=float) - REFRACTION_BOTTOM) / REFRACTION_FADE + 1.0, 0.0, 1.0)
    return np.where(np.asarray(apparent_deg) > 89.9, 0.0, r * fade)


def refract_deg(airless_deg, temperature_c: float, pressure_hpa: float):
    """The seen altitude (degrees) for airless altitudes: the h with h − refraction(h) = airless, by bisection
    (h − refraction(h) rises with h, and refraction stays under 1°). It replaces Skyfield's
    `altaz(temperature_C, pressure_mbar)`, whose iteration starts from the airless altitude and so adds no
    refraction at all once that is below −1°: exactly the Sun's centre at sunrise and sunset seen from a height,
    where it then jumped by about 0.6°. Same values (to 3e-5°) above that. Works on arrays; a float for a float."""
    a = np.asarray(airless_deg, dtype=float)
    lo, hi = a.copy(), a + 1.0
    for _ in range(40):                              # 1° / 2^40: far below a micro-arcsecond
        mid = (lo + hi) / 2
        below = mid - bennett_deg(mid, temperature_c, pressure_hpa) < a
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    out = (lo + hi) / 2
    return float(out) if out.ndim == 0 else out


def seen_altitude(alt_deg: float, obs: Observer) -> float:
    """The altitude as seen through the air, degrees: the airless `alt_deg` plus refraction for the observer's
    temperature and pressure (`refract_deg`, as the exports compute it)."""
    return refract_deg(alt_deg, obs.temperature_c, obs.pressure_hpa)


def sky_state(alt_deg: float, distance_km: float, obs: Observer) -> str:
    """Where the Sun is in the sky's day, from its airless altitude (degrees) and distance: "above horizon" (the
    whole disc up), "on the horizon" (part of it up: between sunrise and the lower limb clearing the horizon, or
    the reverse at sunset), then the twilights by the centre's airless altitude (−6°, −12°, −18°) and "night".
    The horizon is the one sunrise and sunset use (refraction + dip + terrestrial refraction, `Observer.horizon_deg`)."""
    sd = sun_semidiameter_deg(distance_km)
    if alt_deg - sd > obs.horizon_deg:
        return "above horizon"
    if alt_deg + sd > obs.horizon_deg:                 # the upper limb is up: after sunrise, before sunset
        return "on the horizon"
    if alt_deg > -6:
        return "civil twilight"
    if alt_deg > -12:
        return "nautical twilight"
    return "astronomical twilight" if alt_deg > -18 else "night"


def split_events(times, flags, up: int = 1, down: int = 0) -> tuple[list, list]:
    """Split a `find_discrete` result into (times where the flag became `up`, times where it became `down`).

    For risings_and_settings that is (rises, sets); for meridian_transits, (upper transits, lower transits).
    """
    rises = [times[i] for i in range(len(times)) if flags[i] == up]
    sets = [times[i] for i in range(len(times)) if flags[i] == down]
    return rises, sets


def bracketed_crossings(f, edges: np.ndarray, tol_days: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Zero crossings of `f` (TT array -> float array) with one root at most between consecutive `edges`.

    `edges` are sorted TT Julian Dates that cut time into pieces where `f` is monotonic: the Sun's upper and lower
    meridian transits, between which its altitude only rises or only falls. A piece whose ends have opposite signs
    holds exactly one crossing, found by bisection to `tol_days` (1e-8 days, about 1 ms), however short the time
    above or below zero (a sampled search misses intervals shorter than its step).
    Returns (up-crossings, down-crossings) as sorted TT arrays.
    """
    edges = np.asarray(edges, dtype=float)
    v = f(edges)
    a, b = edges[:-1], edges[1:]
    fa, fb = v[:-1], v[1:]
    k = np.flatnonzero((fa > 0) != (fb > 0))
    a, b, fa, rising = a[k].copy(), b[k].copy(), fa[k], fb[k] > 0
    if len(k):
        for _ in range(int(np.ceil(np.log2(max(np.max(b - a), tol_days) / tol_days)))):
            m = (a + b) / 2
            same = (f(m) > 0) == (fa > 0)                    # the root lies in the half whose ends differ in sign
            a, b = np.where(same, m, a), np.where(same, b, m)
    roots = (a + b) / 2
    return roots[rising], roots[~rising]


def rise_set(bodies, obs: Observer, t0, t1):
    """Return (rise_times, set_times) for the window, upper-limb convention.

    The horizon is the observer's (refraction + dip + terrestrial refraction, see :attr:`Observer.horizon_deg`); the semidiameter is taken
    once at the middle of the window (it changes by less than 0.01″ within a day). Both are lists of Skyfield Times.

    Each crossing is bracketed between meridian transits (`bracketed_crossings`), so a night or a day of a few
    minutes near the polar day or night is found too; Skyfield's `risings_and_settings` samples every 6 hours and
    missed those.
    """
    earth, sun, _ = bodies
    mid = ts.tt_jd((t0.tt + t1.tt) / 2)
    sd = sun_semidiameter_deg(sun_position(bodies, obs, mid).distance_km)
    level = obs.horizon_deg - sd                     # the centre's altitude when the upper limb touches the horizon
    v = obs.vantage(earth)
    f_tr = almanac.meridian_transits(bodies_eph(bodies), sun, obs.topos)
    tr, _kind = almanac.find_discrete(t0, t1, f_tr)
    edges = np.concatenate(([float(t0.tt)], np.asarray(tr.tt, dtype=float).reshape(-1), [float(t1.tt)]))
    rises, sets = bracketed_crossings(
        lambda tt: v.at(ts.tt_jd(tt)).observe(sun).apparent().altaz()[0].degrees - level, edges)
    return [ts.tt_jd(x) for x in rises], [ts.tt_jd(x) for x in sets]


def transits(bodies, obs: Observer, t0, t1):
    """Upper meridian transits (local apparent noon) of the Sun in [t0, t1]."""
    _, sun, _ = bodies
    f = almanac.meridian_transits(bodies_eph(bodies), sun, obs.topos)
    times, ev = almanac.find_discrete(t0, t1, f)
    return split_events(times, ev)[0]


def bodies_eph(bodies) -> dict:
    """Skyfield's almanac helpers want an ephemeris-like mapping with 'earth', 'sun' and 'moon' keys."""
    earth, sun, moon = bodies
    return {"earth": earth, "sun": sun, "moon": moon}


def level_crossings(hours, alts, level: float) -> list[tuple[float, bool]]:
    """Where a sampled altitude curve crosses `level` (degrees): (hours, rising) for each crossing, in time order,
    interpolated linearly between the samples (`hours` and `alts` are equal-length sequences). With the day's
    5-minute samples the error is a few seconds: the curve is nearly straight over 5 minutes near the horizon."""
    h, a = np.asarray(hours, float), np.asarray(alts, float) - level
    out = []
    for k in np.nonzero((a[:-1] < 0) != (a[1:] < 0))[0]:
        f = a[k] / (a[k] - a[k + 1])
        out.append((float(h[k] + f * (h[k + 1] - h[k])), bool(a[k + 1] > a[k])))
    return out


def altitude_curve(bodies, obs: Observer, t0, t1, n: int = 289):
    """Sample geometric altitude over [t0,t1] in one vectorised call; returns (fractions, altitudes).

    289 samples = one every 5 minutes over 24 h, plus the end point: enough for a smooth chart.
    """
    jd = np.linspace(t0.tt, t1.tt, n)
    t = ts.tt_jd(jd)
    return np.linspace(0, 1, n), sun_alt_fn(bodies, obs)(t)


def track(bodies, obs: Observer, t0, t1, n: int = 289):
    """The Sun's azimuth and geometric altitude over [t0, t1], sampled in one vectorised call (289 samples: every
    5 minutes over a day); returns (fractions of the span, azimuths, altitudes), degrees."""
    earth, sun, _ = bodies
    t = ts.tt_jd(np.linspace(t0.tt, t1.tt, n))
    alt, az, _dist = obs.vantage(earth).at(t).observe(sun).apparent().altaz()
    return np.linspace(0, 1, n), az.degrees, alt.degrees
