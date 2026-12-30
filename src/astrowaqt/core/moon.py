"""Moon: topocentric position, phase, rise/transit/set, and its physical ephemeris (libration, axis, colongitude,
magnitude) for the export.

Same conventions as :mod:`sun`: `bodies` is the (earth, sun, moon) tuple, positions are apparent and topocentric.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from skyfield import almanac
from skyfield.errors import EphemerisRangeError
from skyfield.nutationlib import iau2000b_radians

from .observer import Observer
from .sun import Position, bodies_eph, split_events
from .timescale import ts

MOON_RADIUS_KM = 1737.4
SYNODIC_DAYS = 29.530588
# Where the Moon is in its orbit, by its geocentric distance (km): perigee ranges over about 356,400 to 370,400 and
# apogee over 404,000 to 406,700, the mean distance is 384,400. Upper bounds of each band, then its words.
DISTANCE_BANDS = ((362_000, "near perigee"), (376_000, "closer than average"), (393_000, "about average"),
                  (401_000, "farther than average"), (math.inf, "near apogee"))
# Supermoon: a full moon within 90 % of perigee (Nolle's definition, under 361,863 km for the extreme perigee of
# 356,400); micromoon: a full moon near apogee. "Full" here is within FULL_BAND degrees of opposition (about a day
# either side), so the word shows on the night of the full moon, not only at its exact minute.
SUPERMOON_KM, MICROMOON_KM, FULL_BAND = 361_863, 405_000, 12.0
# The extremes of the geocentric distance over the centuries around now (km), and the mean (for drawing the Moon to scale).
CLOSEST_KM, FARTHEST_KM, MEAN_KM = 356_400, 406_700, 384_400


def apparent_diameter_arcmin(distance_km: float) -> float:
    """The Moon's apparent diameter, arcminutes, seen from `distance_km` to its centre (29.4' at the farthest,
    33.5' at the closest)."""
    return 2 * math.degrees(math.asin(MOON_RADIUS_KM / distance_km)) * 60


def moon_position(bodies, obs: Observer, t) -> Position:
    """The Moon's airless altitude, azimuth and distance at one instant."""
    earth, _, moon = bodies
    alt, az, dist = obs.vantage(earth).at(t).observe(moon).apparent().altaz()
    return Position(float(alt.degrees), float(az.degrees), float(dist.km))


def moon_semidiameter_deg(distance_km: float) -> float:
    """Apparent radius of the Moon's disc seen from `distance_km` (topocentric distance, so it grows with altitude)."""
    return math.degrees(math.asin(MOON_RADIUS_KM / distance_km))


@dataclass(frozen=True)
class MoonPhase:
    """The Moon's phase at one instant (geocentric, as almanacs give it)."""
    angle: float          # 0..360, 0=new, 180=full (ecliptic longitude difference)
    illumination: float   # percent
    age_days: float
    name: str
    waxing: bool
    to_new_days: float = 0.0    # days until the next new moon
    distance_km: float = 0.0    # geocentric (Earth's centre to the Moon's), the distance orbits are described by
    next_new: object | None = None   # Skyfield Time of the next new moon; None when only estimated


def phase_name(angle: float) -> str:
    """Name of the phase for a Moon − Sun longitude difference in degrees.

    The four principal phases get a ±3° band (about six hours either side of the exact instant), so for example
    "Full Moon" shows on the night of the full moon and not only at its exact second.
    """
    a = angle % 360.0
    tol = 3.0
    for centre, label in ((0, "New Moon"), (90, "First Quarter"), (180, "Full Moon"),
                          (270, "Last Quarter"), (360, "New Moon")):
        if abs(a - centre) <= tol:
            return label
    if a < 90:
        return "Waxing Crescent"
    if a < 180:
        return "Waxing Gibbous"
    if a < 270:
        return "Waning Gibbous"
    return "Waning Crescent"


def moon_phase(bodies, t) -> MoonPhase:
    """Phase angle, illuminated fraction (percent), age (days since new moon) and phase name at `t`."""
    eph = bodies_eph(bodies)
    angle = float(almanac.moon_phase(eph, t).degrees)
    illum = float(almanac.fraction_illuminated(eph, "moon", t)) * 100.0
    age, to_new, next_new = _new_moon_days(eph, t, angle)
    earth, _, moon = bodies
    dist = float(earth.at(t).observe(moon).distance().km)
    return MoonPhase(angle, illum, age, phase_name(angle), angle < 180.0, to_new, dist, next_new)


QUARTERS = ("New Moon", "First Quarter", "Full Moon", "Third Quarter")     # PhaseEvent.phase 0..3


@dataclass(frozen=True)
class PhaseEvent:
    """One principal phase: `phase` indexes QUARTERS, `time` is its Skyfield Time, `distance_km` the Moon's
    geocentric distance then (for the supermoon / micromoon test)."""
    phase: int
    time: object
    distance_km: float


def phase_events(bodies, t0, t1) -> list[PhaseEvent]:
    """Every new moon, first quarter, full moon and third quarter in [t0, t1], in time order. One search for all
    four (about a tenth of a second for a year), the distances in one vectorised call. Raises
    EphemerisRangeError when the window is not covered by the kernel."""
    times, phases = almanac.find_discrete(t0, t1, almanac.moon_phases(bodies_eph(bodies)))
    if not len(times):
        return []
    earth, _, moon = bodies
    dist = earth.at(times).observe(moon).distance().km
    return [PhaseEvent(int(phases[i]), times[i], float(dist[i])) for i in range(len(times))]


def distance_words(geo_km: float, angle: float) -> str:
    """The Moon's distance in words, from its geocentric distance (km) and phase angle (degrees, 180 = full):
    "supermoon" or "micromoon" for a full moon near perigee or apogee, otherwise its place in the orbit (see
    DISTANCE_BANDS), e.g. "closer than average"."""
    if abs(angle - 180.0) <= FULL_BAND:
        if geo_km < SUPERMOON_KM:
            return "supermoon"
        if geo_km > MICROMOON_KM:
            return "micromoon"
    return next(words for top, words in DISTANCE_BANDS if geo_km < top)


# (previous new moon TT, next new moon TT, next new moon Time or None when estimated) around recent queries, the
# newest last. Callers may ask every second: with this cache, a 62-day phase search runs once per lunation
# instead of on every tick. Several spans are kept, because callers also ask at other dates (a season day, a
# place's own clock time) in the same second: with one span they pushed each other out and every query searched.
_new_moon_spans: list = []
NEW_MOON_SPANS = 8


def _new_moon_days(eph, t, angle: float) -> tuple[float, float, object | None]:
    """(days since the last new moon, days until the next one, the next one's Skyfield Time). The surrounding new
    moons are cached, so a 1 s refresh costs nothing. The Time is None when the next new moon is only estimated.

    Falls back to an estimate from the phase angle (mean synodic month) when the search window runs off the
    ephemeris file, or when no new moon was found in the 31 days before `t`; when none is found in the 31 days
    after, the next one is taken one mean synodic month after the last.
    """
    tt = float(t.tt)
    for span in reversed(_new_moon_spans):
        if span[0] <= tt < span[1]:
            return tt - span[0], span[1] - tt, span[2]
    estimate = angle / 360.0 * SYNODIC_DAYS
    # ±31 days always holds the new moon before `t` (a lunation is 29.5 days) and usually the one after it
    t0, t1 = ts.tt_jd(tt - 31.0), ts.tt_jd(tt + 31.0)
    try:
        times, phases = almanac.find_discrete(t0, t1, almanac.moon_phases(eph))
    except EphemerisRangeError:            # search ran off the kernel: estimate from the phase angle
        return estimate, SYNODIC_DAYS - estimate, None
    news = [times[i] for i in range(len(times)) if phases[i] == 0]                # phase 0 = new moon
    before = [float(x.tt) for x in news if float(x.tt) <= tt]
    after = [x for x in news if float(x.tt) > tt]
    if not before:
        return estimate, SYNODIC_DAYS - estimate, None
    nxt = after[0] if after else None
    span = (before[-1], float(nxt.tt) if nxt is not None else before[-1] + SYNODIC_DAYS, nxt)
    _new_moon_spans.append(span)
    del _new_moon_spans[:-NEW_MOON_SPANS]
    return tt - before[-1], span[1] - tt, nxt


def rise_transit_set(bodies, obs: Observer, t0, t1):
    """Moon events in [t0,t1] as three lists of Skyfield Times: (rises, upper transits, sets).

    Upper-limb convention on the observer's horizon, like :func:`sun.rise_set`; the semidiameter is taken at the
    middle of the window. Any list may be empty: the Moon rises about 50 minutes later each day, so some local
    days have no moonrise or no moonset.
    """
    rises, sets = rise_set(bodies, obs, t0, t1)
    g = almanac.meridian_transits(bodies_eph(bodies), bodies[2], obs.topos)
    times, ev = almanac.find_discrete(t0, t1, g)
    transits = split_events(times, ev)[0]
    return rises, transits, sets


# How `horizon_crossings` looks for the Moon's rises and sets (days, degrees)
SAMPLE_D = 1 / 24                       # the altitude curve is sampled this often ...
# ... and a turning point this close to the horizon is located itself: between two samples the curve bulges 0.5° at
# most, so a farther one hides nothing
GRAZE_DEG = 1.0
TURN_D = 10 / 1440                      # the spacing of the three samples that locate it
CROSSING_TOL_D = 1e-9                   # rise and set times are refined to this (about 0.1 ms)
SECTIONS = 13                           # pieces an interval is cut into per vectorised call: 13^7 take an hour there


def horizon_crossings(above, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Moonrises and moonsets in [lo, hi] (TT Julian Dates), as two sorted TT arrays. `above(tt)` gives the height in
    degrees of the Moon's limb (or centre) over the horizon at an array of TT; positive while it is up.

    Near the polar circles the Moon can be up, or down, for minutes only, around its highest or lowest point, which a
    sampled search steps over. Its declination changes by up to 6° a day, so that point is not at the meridian transit
    (as `sun.rise_set` can take it to be) but minutes away at 65° to 70° latitude, and hours near the poles. Here
    the curve is sampled every hour, and a turning point near the horizon (a parabola through three samples) is
    located on the curve and becomes a sample too. The curve then only rises or only falls between neighbouring
    samples, and each change of sign is one event.
    """
    tt = np.linspace(lo, hi, max(3, math.ceil((hi - lo) / SAMPLE_D) + 1))
    y = above(tt)
    turn, height = _parabola_top(tt[1:-1], tt[1] - tt[0], y[:-2], y[1:-1], y[2:])
    near = turn[(np.abs(turn - tt[1:-1]) <= tt[1] - tt[0]) & (np.abs(height) < GRAZE_DEG)]
    if len(near):
        d = min(TURN_D, (hi - lo) / 2)
        mid = np.clip(near, lo + d, hi - d)                  # never outside [lo, hi]: the ephemeris may end there
        y3 = above(np.concatenate((mid - d, mid, mid + d))).reshape(3, -1)
        turn, _height = _parabola_top(mid, d, *y3)
        turn = np.unique(np.clip(np.where(np.abs(turn - near) <= SAMPLE_D, turn, near), lo, hi))
        tt, order = np.unique(np.concatenate((tt, turn)), return_index=True)
        y = np.concatenate((y, above(turn)))[order]
    k = np.flatnonzero((y[:-1] > 0) != (y[1:] > 0))
    a, b, rising = tt[k], tt[k + 1], y[k + 1] > 0
    share = np.arange(1, SECTIONS) / SECTIONS
    while len(k) and np.max(b - a) > CROSSING_TOL_D:
        cuts = a + np.multiply.outer(share, b - a)
        passed = (above(cuts.ravel()).reshape(cuts.shape) > 0) == rising
        i = np.where(passed.any(axis=0), passed.argmax(axis=0), SECTIONS - 1)    # the first cut after the event
        ends = np.vstack((a, cuts, b))
        a, b = ends[i, np.arange(len(k))], ends[i + 1, np.arange(len(k))]
    return b[rising], b[~rising]


def _parabola_top(mid, step: float, before, at, after) -> tuple[np.ndarray, np.ndarray]:
    """(time, value) of the turning point of the parabola through three samples `step` apart, the middle one at
    `mid` (arrays). Infinitely far away where the three lie on a straight line."""
    slope, bend = (after - before) / 2, after - 2 * at + before
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(bend != 0, -slope / bend, np.inf)
        return mid + x * step, np.where(bend != 0, at + slope * x / 2, np.inf)


def rise_set(bodies, obs: Observer, t0, t1):
    """Moon rises and sets in [t0, t1] as two lists of Skyfield Times, as `rise_transit_set` finds them, without
    the transit search (the crescent's evenings need only the moonset). However short the time up or down, it is
    found (`horizon_crossings`)."""
    earth, _, moon = bodies
    mid = ts.tt_jd((t0.tt + t1.tt) / 2)
    sd = moon_semidiameter_deg(moon_position(bodies, obs, mid).distance_km)
    level = obs.horizon_deg - sd                     # the centre's altitude when the upper limb touches the horizon
    v = obs.vantage(earth)

    def above(tt):
        """Height (degrees) of the upper limb over the horizon at each TT."""
        t = ts.tt_jd(tt)
        t._nutation_angles_radians = iau2000b_radians(t)     # the short series, as Skyfield's own searches: faster
        return v.at(t).observe(moon).apparent().altaz()[0].degrees - level
    rises, sets = horizon_crossings(above, float(t0.tt), float(t1.tt))
    return [ts.tt_jd(x) for x in rises], [ts.tt_jd(x) for x in sets]


# ---------------------------------------------------------------------------------------- physical ephemeris
INCLINATION_DEG = 1.54242               # the Moon's equator to the ecliptic (Meeus, Astronomical Algorithms ch. 53)
# Visual magnitude: V = H + 5 log10(r Δ) + 0.026 |i| + 4e-9 i^4 (r, Δ in au, phase angle i in degrees), Allen's phase
# law. H = +0.23 matches JPL Horizons' magnitudes of the Moon to 0.002 (their header gives V(1,0) = +0.21).
MAGNITUDE_H = 0.23
AU_KM = 149_597_870.7


@dataclass
class PhysicalEphemeris:
    """The Moon's face as seen at an array of instants (all numpy arrays, degrees): the libration (`lib_lon`,
    `lib_lat`: the selenographic longitude and latitude of the observer, east positive, as JPL Horizons' #14), the
    position angle of the Moon's axis (`axis`, 0-360 from the north point of the disc through east, Horizons' #17),
    the Sun's selenographic longitude and latitude (`sun_lon`, `sun_lat`, Horizons' #15) and the colongitude
    (`colong` = 90° - `sun_lon`, 0-360: 270 at new moon, 0 at first quarter, 90 at full)."""
    lib_lon: object
    lib_lat: object
    axis: object
    sun_lon: object
    sun_lat: object
    colong: object


def _arguments(T) -> tuple:
    """Meeus' fundamental arguments at the array Time `T`, radians: (Julian centuries from J2000 TT, D, M, M', F,
    Omega, E) (Astronomical Algorithms 47.2-47.6)."""
    t = (np.asarray(T.tt, dtype=float) - 2451545.0) / 36525.0
    d = np.radians(297.8501921 + 445267.1114034 * t - 0.0018819 * t**2 + t**3 / 545868 - t**4 / 113065000)
    m = np.radians(357.5291092 + 35999.0502909 * t - 0.0001536 * t**2 + t**3 / 24490000)
    mp = np.radians(134.9633964 + 477198.8675055 * t + 0.0087414 * t**2 + t**3 / 69699 - t**4 / 14712000)
    f = np.radians(93.2720950 + 483202.0175233 * t - 0.0036539 * t**2 - t**3 / 3526000 + t**4 / 863310000)
    om = np.radians(125.0445479 - 1934.1362891 * t + 0.0020754 * t**2 + t**3 / 467441 - t**4 / 60616000)
    return t, d, m, mp, f, om, 1.0 - 0.002516 * t - 0.0000074 * t**2


def _physical_terms(t, d, m, mp, f, om, e) -> tuple:
    """(rho, sigma, tau) of the physical libration, degrees (Meeus 53, the largest terms: about 0.04° at most)."""
    k1, k2 = np.radians(119.75 + 131.849 * t), np.radians(72.56 + 20.186 * t)
    sin, cos = np.sin, np.cos
    rho = (-0.02752 * cos(mp) - 0.02245 * sin(f) + 0.00684 * cos(mp - 2 * f) - 0.00293 * cos(2 * f)
           - 0.00085 * cos(2 * f - 2 * d) - 0.00054 * cos(mp - 2 * d) - 0.00020 * sin(mp + f)
           - 0.00020 * cos(mp + 2 * f) - 0.00020 * cos(mp - f) + 0.00014 * cos(mp + 2 * f - 2 * d))
    sigma = (-0.02816 * sin(mp) + 0.02244 * cos(f) - 0.00682 * sin(mp - 2 * f) - 0.00279 * sin(2 * f)
             - 0.00083 * sin(2 * f - 2 * d) + 0.00069 * sin(mp - 2 * d) + 0.00040 * cos(mp + f)
             - 0.00025 * sin(2 * mp) - 0.00023 * sin(mp + 2 * f) + 0.00020 * cos(mp - f) + 0.00019 * sin(mp - f)
             + 0.00013 * sin(mp + 2 * f - 2 * d) - 0.00010 * cos(mp - 3 * f))
    tau = (0.02520 * e * sin(m) + 0.00473 * sin(2 * mp - 2 * f) - 0.00467 * sin(mp) + 0.00396 * sin(k1)
           + 0.00276 * sin(2 * mp - 2 * d) + 0.00196 * sin(om) - 0.00183 * cos(mp - f) + 0.00115 * sin(mp - 2 * d)
           - 0.00096 * sin(mp - d) + 0.00046 * sin(2 * f - 2 * d) - 0.00039 * sin(mp - f)
           - 0.00032 * sin(mp - m - d) + 0.00027 * sin(2 * mp - m - 2 * d) + 0.00023 * sin(k2)
           - 0.00014 * sin(2 * d) + 0.00014 * cos(2 * mp - 2 * f) - 0.00012 * sin(mp - 2 * f)
           - 0.00012 * sin(2 * mp) + 0.00011 * sin(2 * mp - 2 * m - 2 * d))
    return rho, sigma, tau


def _selenographic(lam, beta, dpsi, f, om, rho, sigma, tau) -> tuple:
    """Selenographic (longitude, latitude) in degrees of the direction (lam, beta) (true ecliptic of date,
    radians), optical plus physical libration (Meeus 53.1); the longitude in -180..180, east positive."""
    i = math.radians(INCLINATION_DEG)
    w = lam - dpsi - om
    a = np.arctan2(np.sin(w) * np.cos(beta) * math.cos(i) - np.sin(beta) * math.sin(i), np.cos(w) * np.cos(beta))
    b1 = np.arcsin(-np.sin(w) * np.cos(beta) * math.sin(i) - np.sin(beta) * math.cos(i))
    l2 = -tau + (rho * np.cos(a) + sigma * np.sin(a)) * np.tan(b1)
    b2 = sigma * np.cos(a) - rho * np.sin(a)
    return (np.degrees(a - f) + l2 + 180.0) % 360.0 - 180.0, np.degrees(b1) + b2, a


def physical_ephemeris(T, moon_lam, moon_beta, moon_ra, moon_km, geo_lam, geo_beta, geo_km, sun_lam,
                       sun_km) -> PhysicalEphemeris:
    """The Moon's libration, axis and the Sun's selenographic place at the array Time `T` (Meeus, Astronomical
    Algorithms ch. 53). `moon_*`: the Moon as the observer sees it (apparent, true ecliptic and equator of date:
    longitude, latitude and RA in radians, distance in km); seen from the place this gives the topocentric
    libration. `geo_*` and `sun_*`: the geocentric Moon and Sun, for the Sun's selenographic place. Checked against
    JPL Horizons (DE441, 2026): libration within 0.01° in longitude and 0.03° in latitude, axis 0.005°, the Sun's
    longitude 0.002°."""
    t, d, m, mp, f, om, e = _arguments(T)
    rho, sigma, tau = _physical_terms(t, d, m, mp, f, om, e)
    dpsi, deps = T._nutation_angles_radians            # Skyfield's (or the export's interpolated) IAU 2000A
    eps = T._mean_obliquity_radians + deps
    lon, lat, a = _selenographic(moon_lam, moon_beta, dpsi, f, om, rho, sigma, tau)
    # the axis: Meeus 53.2, with the observer's RA so that it is the angle seen from the place
    i_r = math.radians(INCLINATION_DEG) + np.radians(rho)
    v = om + dpsi + np.radians(sigma) / math.sin(math.radians(INCLINATION_DEG))
    x = np.sin(i_r) * np.sin(v)
    y = np.sin(i_r) * np.cos(v) * np.cos(eps) - np.cos(i_r) * np.sin(eps)
    axis = np.degrees(np.arcsin(np.clip(np.hypot(x, y) * np.cos(moon_ra - np.arctan2(x, y)) / np.cos(np.radians(lat)),
                                        -1.0, 1.0))) % 360.0
    # the Sun seen from the Moon: its geocentric place pushed by the Moon's offset (Meeus 53, "selenographic
    # position of the Sun"); the Moon is 1/400 of the Sun's distance, so first order is enough
    k = np.asarray(geo_km) / np.asarray(sun_km)
    lam_h = sun_lam + math.pi + k * np.cos(geo_beta) * np.sin(sun_lam - geo_lam)
    s_lon, s_lat, _a = _selenographic(lam_h, k * np.asarray(geo_beta), dpsi, f, om, rho, sigma, tau)
    return PhysicalEphemeris(lon, lat, axis, s_lon % 360.0, s_lat, (90.0 - s_lon) % 360.0)


def phase_angle(observer_to_moon_km, moon_to_sun_km):
    """The angle Sun - Moon - observer in degrees (0 at full, 180 at new), from the observer-to-Moon and
    Moon-to-Sun position vectors (km, shape (3, n)): JPL Horizons' S-T-O (#24)."""
    a, b = -np.asarray(observer_to_moon_km), np.asarray(moon_to_sun_km)
    c = np.sum(a * b, axis=0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def magnitude(phase_deg, moon_km, sun_moon_km):
    """The Moon's visual magnitude from its phase angle (degrees), its distance from the observer and from the Sun
    (km): about -12.7 at full moon, -10 at a quarter, fainter than -6 for a thin crescent (see MAGNITUDE_H)."""
    i = np.abs(np.asarray(phase_deg, dtype=float))
    rd = np.asarray(moon_km, dtype=float) * np.asarray(sun_moon_km, dtype=float) / AU_KM**2
    return MAGNITUDE_H + 5.0 * np.log10(rd) + 0.026 * i + 4e-9 * i**4
