"""A year of the Sun at local noon and midnight.

One vectorised search finds every meridian transit of the local calendar year: the upper ones are local apparent
noon (the day's highest altitude, the Dhuhr instant), the lower ones the night's lowest altitude. From the noons
come the Sun's declination, where a vertical stick's shadow points, and the zenith passages: the noons when the Sun
passes (almost) straight overhead, which happen only between the tropics, twice a year. For each passage,
`Passage` says where on Earth the Sun is exactly overhead at that noon (the subsolar point: on the observer's
meridian, a little north or south), how far that is, and when that point crosses the observer's latitude.

Positions are apparent and topocentric, without refraction, like `sun.sun_position`; the subsolar
point is geocentric (the point whose geodetic vertical passes through the Sun's centre)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from geographiclib.geodesic import Geodesic
from skyfield.api import wgs84

from .observer import Observer
from .timescale import CivilDate, day_bounds, to_civil, ts

# Above this noon altitude a 1 m stick's shadow is under 2 mm: shown as "Sun overhead", not as a length.
OVERHEAD_DEG = 89.9
CROSS_STEPS = 3                 # Newton steps for the crossing of the observer's latitude (each: about 1000x closer)


@dataclass(frozen=True)
class Passage:
    """Where the Sun is straight overhead at a zenith passage's noon, and when it is at the observer's latitude.

    `lat`, `lon` (degrees, geodetic) are the subsolar point at noon: on the observer's meridian (to well under
    0.001 degree), north or south of the observer. `km` is the geodesic distance from the observer to it (WGS-84)
    and `north` says it lies north of the observer. `cross` is the Skyfield Time, the same day, when the subsolar
    point crosses the observer's latitude (the Sun moving north or south through it), and `cross_lon` its longitude
    then; `northward` says the Sun is moving north."""
    lat: float
    lon: float
    km: float
    north: bool
    cross: object
    cross_lon: float
    northward: bool


@dataclass(frozen=True)
class SunYear:
    """The Sun at each local noon of one local calendar year (index i = the i-th day of the year).

    `noons` is an array Skyfield Time of the upper transits; `dates` the local (month, day) of each. Angles are
    degrees: `noon_alt` the altitude at noon, `noon_dec` the apparent declination (equinox of date) then, and
    `low_alt` the altitude at the lower transit after that noon (the following night's lowest). `north` is True
    where the Sun is north of the zenith at noon (so a shadow points south). `zenith` lists the indices of the zenith
    passages (empty outside the tropics)."""
    year: int
    noons: object
    dates: list[tuple[int, int]]
    noon_alt: np.ndarray
    noon_dec: np.ndarray
    low_alt: np.ndarray
    north: np.ndarray
    zenith: list[int]
    passages: list[Passage] = ()                    # one per entry of `zenith`, in the same order

    def index(self, month: int, day: int) -> int | None:
        """The row of local date (month, day), or None when that day has no noon in the list."""
        try:
            return self.dates.index((month, day))
        except ValueError:
            return None

    def month(self, month: int) -> list[int]:
        """The rows of local month `month` (1-12), in date order."""
        return [i for i, (m, _d) in enumerate(self.dates) if m == month]


def _transits(v, sun, guess_tt: np.ndarray, ha_deg: float, steps: int) -> np.ndarray:
    """Refine the TT Julian Dates `guess_tt` (each within an hour of the event) to the instants when the Sun's
    topocentric hour angle is `ha_deg` (0 = upper transit, 180 = lower), all at once. Each step moves every guess
    by its hour-angle error at the mean solar rate (360° per day); the Sun's true rate differs by under 0.3 %, so
    the error shrinks at least 300-fold per step: two steps take a guess 17 minutes off to well under a second.
    Each step is one vectorised position call; nutation is most of its cost."""
    tt = guess_tt
    for _ in range(steps):
        ha = v.at(ts.tt_jd(tt)).observe(sun).apparent().hadec()[0].hours * 15.0
        err = (ha - ha_deg + 180.0) % 360.0 - 180.0                 # wrapped to -180..180
        tt = tt - err / 360.0
    return tt


def compute_year(bodies, obs: Observer, year: int, utc_offset_hours: float) -> SunYear:
    """Every local noon of `year` (local midnight 1 January to local midnight 1 January of the next year, at
    `utc_offset_hours`) with the values `SunYear` describes, each to well under a second. A few vectorised position
    calls, about 0.1 s. Raises Skyfield's EphemerisRangeError when the kernel does not cover the year.

    The first guess for a day's noon is its local mean noon (12:00 at the observer's longitude); the equation of
    time keeps the true noon within 17 minutes of it. The day count includes the 1582 change of calendar, since the
    days are taken between the local midnights `day_bounds` gives."""
    earth, sun, _ = bodies
    t0 = day_bounds(CivilDate(year, 1, 1), utc_offset_hours)[0]
    t1 = day_bounds(CivilDate(year + 1, 1, 1), utc_offset_hours)[0]
    n = int(round(t1.tt - t0.tt))
    # local mean noon of each day, as a fraction of the day after local midnight
    mean_noon = 0.5 + (utc_offset_hours - obs.lon / 15.0) / 24.0
    first = t0.tt + np.arange(n) + mean_noon
    v = obs.vantage(earth)                                          # built once for all the calls below
    noon_tt = _transits(v, sun, first, 0.0, 2)
    # the following night's lower transit is within seconds of noon + 12 h: one step is enough
    low_tt = _transits(v, sun, noon_tt + 0.5, 180.0, 1)
    noons = ts.tt_jd(noon_tt)
    app = v.at(noons).observe(sun).apparent()
    alt, az, _ = app.altaz()
    dec = app.radec(epoch="date")[1].degrees
    low = v.at(ts.tt_jd(low_tt)).observe(sun).apparent().altaz()[0].degrees
    north = np.cos(np.radians(az.degrees)) > 0                      # azimuth near 0°: the Sun to the north
    dates = []
    for t in noon_tt:
        c = to_civil(ts.tt_jd(t), utc_offset_hours)
        dates.append((c.month, c.day))
    zenith = zenith_days(alt.degrees, north)
    passages = [passage(earth, sun, obs, noons[i], float(dec[min(i + 1, n - 1)] - dec[max(i - 1, 0)])) for i in zenith]
    return SunYear(year, noons, dates, alt.degrees, dec, low, north, zenith, passages)


def subsolar(earth, sun, t) -> tuple[float, float]:
    """(latitude, longitude) in degrees of the point on Earth with the Sun straight overhead at Time `t`."""
    sub = wgs84.subpoint_of(earth.at(t).observe(sun).apparent())
    return float(sub.latitude.degrees), float(sub.longitude.degrees)


def passage(earth, sun, obs: Observer, noon, dec_change: float) -> Passage:
    """The `Passage` of a zenith passage at Time `noon`. `dec_change` is the Sun's declination change over the two
    days around it (degrees; its sign is the way the Sun moves), the first guess of how fast the subsolar point
    moves in latitude; Newton steps on the real subsolar point then find the crossing of the observer's latitude to
    well under a second."""
    lat, lon = subsolar(earth, sun, noon)
    rate = dec_change / 2 or 1e-9                    # degrees per day
    tt = noon.tt
    for _ in range(CROSS_STEPS):
        tt += (obs.lat - subsolar(earth, sun, ts.tt_jd(tt))[0]) / rate
    cross = ts.tt_jd(tt)
    g = Geodesic.WGS84.Inverse(obs.lat, obs.lon, lat, lon)
    return Passage(lat, lon, g["s12"] / 1000.0, lat > obs.lat, cross, subsolar(earth, sun, cross)[1], rate > 0)


def zenith_days(noon_alt: np.ndarray, north: np.ndarray) -> list[int]:
    """Indices of the zenith passages: where the noon Sun moves from one side of the zenith to the other between
    two days, the day of the two with the higher noon altitude."""
    out = []
    for i in range(len(north) - 1):
        if north[i] != north[i + 1]:
            out.append(i if noon_alt[i] >= noon_alt[i + 1] else i + 1)
    return out


def shadow_length(alt: float, height: float = 1.0) -> float | None:
    """Length of the shadow of a vertical stick `height` long (same unit) with the Sun at altitude `alt` degrees;
    None when the Sun is not above the horizon (no shadow)."""
    if alt <= 0:
        return None
    return height / math.tan(math.radians(alt))
