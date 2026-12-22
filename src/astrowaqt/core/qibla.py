"""Qibla direction / distance (Karney geodesics), solar-Qibla times, and the days the Sun passes over the Kaaba
(every vertical shadow then points away from the Qibla) or over the opposite point of the Earth (toward it)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from geographiclib.geodesic import Geodesic

from . import sun as S
from .events import az_crossings, az_diff
from .observer import Observer
from .sun_year import compute_year
from .timescale import ts

KAABA_LAT = 21.422487
KAABA_LON = 39.826206

# How far the shadow method can be trusted at a Qibla time (shown as a caution note under the dial's shadow view).
HIGH_SUN_ALT = 70.0         # degrees: above this the shadow is shorter than 0.36 of the stick, hard to read
FAST_TURN = 1.0             # degrees per minute: the shadow turns this fast or faster, so timing must be exact
LOW_SUN_ALT = 10.0          # degrees: below this the shadow is long, faint and easily blocked or shifted
UNRELIABLE_SUN_ALT = 85.0   # degrees: above this the shadow is under 0.09 of the object, a blob with no direction
ALIGN_WINDOW_H = 3.0        # hours either side of a Kaaba passage searched for the exact alignment here
# km: closer than this the Kaaba is in sight (the Masjid al-Haram is about 1 km across with its courtyards), so a
# bearing, a Qibla time or a shadow direction has no use: one faces the Kaaba itself. At 0 km the bearing is not
# even defined (the geodesic has no direction).
AT_KAABA_KM = 1.0


@dataclass(frozen=True)
class Qibla:
    """Direction and distance from a place to the Kaaba along the WGS-84 geodesic (shortest path)."""
    azimuth: float       # geodetic initial bearing, degrees from true north
    distance_km: float
    back_azimuth: float

    @property
    def at_kaaba(self) -> bool:
        """True within AT_KAABA_KM of the Kaaba: face the Kaaba itself, the bearing means nothing there."""
        return self.distance_km < AT_KAABA_KM


def qibla(lat: float, lon: float) -> Qibla:
    """Qibla bearing and distance for a place, from Karney's geodesic algorithm (accurate to nanometres)."""
    g = Geodesic.WGS84.Inverse(lat, lon, KAABA_LAT, KAABA_LON)
    az = g["azi1"] % 360.0
    return Qibla(az, g["s12"] / 1000.0, g["azi2"] % 360.0)


def great_circle_bearing(lat: float, lon: float) -> float:
    """The Qibla bearing on a spherical Earth (degrees from true north): the great-circle initial bearing most
    published tables and phone apps give. It differs from the WGS-84 geodesic `qibla` by up to about 0.2°, so a
    table can be compared with the source it came from."""
    p1, p2 = np.radians(lat), np.radians(KAABA_LAT)
    dl = np.radians(KAABA_LON - lon)
    az = np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)))
    return float(az % 360.0)


@dataclass(frozen=True)
class SolarQibla:
    """A moment when the Sun stands in the Qibla direction, or exactly opposite it, with the Sun's position then
    (for the shadow view of the Qibla dial: the shadow points to az + 180 and is 1 / tan(alt) stick lengths long)."""
    time: object
    toward: bool         # True: sun is in the Qibla direction; False: shadow points to Qibla
    az: float = 0.0      # Sun azimuth, degrees from true north
    alt: float = 0.0     # Sun altitude (geometric), degrees
    turn: float = 0.0    # how fast the Sun's azimuth (so the shadow) turns then, degrees per minute

    @property
    def caution(self) -> str:
        """"high" (short, fast-turning shadow), "low" (long, faint shadow) or "" when the shadow is easy to use."""
        if self.alt > HIGH_SUN_ALT or self.turn >= FAST_TURN:
            return "high"
        if self.alt < LOW_SUN_ALT:
            return "low"
        return ""


def solar_qibla_times(bodies, obs: Observer, t0, t1, nutation=None,
                      azimuth: float | None = None) -> list[SolarQibla]:
    """Moments in [t0, t1] when the Sun's azimuth equals the Qibla bearing (face the Sun) or its opposite (follow
    the shadow), in time order. Only moments with the Sun above the horizon count: a shadow needs a Sun.
    `azimuth` (degrees from true north) searches another bearing instead of the Qibla (the globe mode's Two
    points: the bearing from A to B); `toward` then means the Sun stands in that direction.

    `nutation`, when given, is called with every Time before the Sun's position is computed, to set interpolated
    nutation angles on it (`export.calc.hourly_nutation`): a search over months or years then runs about three
    times faster. Searches over a day or a week leave it out."""
    q = qibla(obs.lat, obs.lon).azimuth if azimuth is None else azimuth % 360.0
    az_fn = S.sun_az_fn(bodies, obs)
    alt_fn = S.sun_alt_fn(bodies, obs)
    if nutation is not None:
        az_raw, alt_raw = az_fn, alt_fn

        def az_fn(t):
            nutation(t)
            return az_raw(t)

        def alt_fn(t):
            nutation(t)
            return alt_raw(t)
    found = []
    for target, toward in ((q, True), ((q + 180.0) % 360.0, False)):
        times = az_crossings(az_fn, t0, t1, target)
        if len(times) == 0:
            continue
        alts, azs = alt_fn(times), az_fn(times)           # one vectorised call each for all candidates
        # turning rate: the azimuth change from 30 s before to 30 s after each moment (wrapped across north)
        tt = np.atleast_1d(times.tt)
        before, after = az_fn(ts.tt_jd(tt - 30 / 86400)), az_fn(ts.tt_jd(tt + 30 / 86400))
        turns = np.abs(az_diff(after, before))
        found += [SolarQibla(times[i], toward, float(azs[i]), float(alts[i]), float(turns[i]))
                  for i in range(len(times)) if alts[i] > 0]
    found.sort(key=lambda s: s.time.tt)
    return found


@dataclass(frozen=True)
class KaabaDay:
    """A passage of the Sun over the Kaaba (`over_kaaba`: every vertical shadow, where it is day, points straight
    away from the Qibla) or over its antipode (shadows point toward the Qibla), seen from one place.

    `time` is the local noon at the Kaaba (or the antipode) on the day the Sun passes nearest to straight overhead:
    it is then within a few km of the zenith there, not exactly over it. `alt` is the Sun's geometric altitude at
    the place then (degrees); below 0 the passage is of no use there (night). `align` is the moment nearest to it,
    within ALIGN_WINDOW_H hours, when the Sun at the place is exactly in the Qibla direction (over the Kaaba) or
    exactly opposite (over the antipode): a minute or two later or earlier, because the point under the Sun passes
    a few km to the side of the Kaaba. None at night or when there is none. `zenith_off` is how far the Sun is from
    straight overhead at the Kaaba (or the antipode) at `time`, in degrees (0.01 degrees is about 1.1 km on the
    ground): the passage's precision that year."""
    time: object
    over_kaaba: bool
    alt: float
    align: SolarQibla | None
    zenith_off: float = 0.0

    @property
    def usable(self) -> bool:
        return self.alt > 0


def kaaba_moments(bodies, year: int) -> list[tuple[object, bool]]:
    """The Sun's passages over the Kaaba (True) and over its antipode (False) in UTC calendar year `year`, as
    (Time, over_kaaba) in time order: the local noon there on each zenith-passage day. Independent of the observer,
    so it can be cached by year. Two `compute_year` calls, about 0.2 s; raises EphemerisRangeError outside the
    ephemeris."""
    out = []
    for (lat, lon), over in (((KAABA_LAT, KAABA_LON), True), ((-KAABA_LAT, KAABA_LON - 180.0), False)):
        y = compute_year(bodies, Observer(lat, lon, 0.0), year, 0.0)
        out += [(y.noons[i], over) for i in y.zenith]
    return sorted(out, key=lambda m: m[0].tt)


def kaaba_day(bodies, obs: Observer, time, over_kaaba: bool) -> KaabaDay:
    """The `KaabaDay` of the passage at Time `time` for observer `obs`: the Sun's altitude there then and, by day,
    the nearest exact alignment of the same kind (see the class docstring)."""
    alt = float(S.sun_alt_fn(bodies, obs)(time))
    align = None
    if alt > 0:
        w = ALIGN_WINDOW_H / 24
        near = [q for q in solar_qibla_times(bodies, obs, ts.tt_jd(time.tt - w), ts.tt_jd(time.tt + w))
                if q.toward == over_kaaba]
        align = min(near, key=lambda q: abs(q.time.tt - time.tt), default=None)
    there = Observer(KAABA_LAT, KAABA_LON, 0.0) if over_kaaba else Observer(-KAABA_LAT, KAABA_LON - 180.0, 0.0)
    zenith_off = 90.0 - float(S.sun_alt_fn(bodies, there)(time))
    return KaabaDay(time, over_kaaba, alt, align, zenith_off)
