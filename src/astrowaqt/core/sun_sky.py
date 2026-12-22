"""A year of the Sun's place in the sky: its altitude and azimuth every few minutes
of every local day, and per day the equation of time and the declination.

A row of the table is one day's sun path (the Sun's arc across the sky dome, and its azimuth through the day); a
column is one clock time on every day of the year (the figure of eight the Sun traces when it is seen at the same
clock time all year, the analemma).

A year of samples every 10 minutes is about 53 000 positions. Asking Skyfield for each costs about 2 s (nutation is
most of it), so the Sun's apparent right ascension and declination are computed once per local midnight (367
instants) and interpolated linearly in between; the hour angle comes from the Greenwich mean sidereal time of every
sample (cheap: no nutation) plus the equation of the equinoxes, also interpolated. The curvature of the Sun's motion
over one day keeps the interpolation error under 0.001°, and the positions are geocentric: the Sun's parallax
(at most 8.8″) is left out. That is far below what a chart can show; exact values come from Skyfield itself.

Altitudes are airless (no refraction), like `sun.sun_position`. The clock is the fixed `utc_offset`
for the whole year (compute a new table when the offset changes, at a daylight saving switch)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .observer import Observer
from .timescale import CivilDate, day_bounds, to_civil, ts

STEP_MIN = 10                                       # minutes between samples of a day


@dataclass(frozen=True)
class SunSky:
    """The Sun's position at every STEP_MIN minutes of each local day of one year (row i = the i-th day).

    `t0` is the TT Julian Date of local midnight starting 1 January; `day_tt[i]` that of day i's midnight. `alt` and
    `az` are (days, samples) arrays of degrees, with sample k at k * `step` minutes after local midnight; the last
    sample is the next midnight (24:00), so a row is a closed day. `dec` is the Sun's apparent declination (degrees,
    equator of date) and `eot` the equation of time (minutes; positive: a sundial is ahead of the mean clock), both at
    each day's local mean noon. `dates` holds the local (month, day) of each row."""
    year: int
    offset: float
    step: int
    day_tt: np.ndarray
    dates: list[tuple[int, int]]
    alt: np.ndarray
    az: np.ndarray
    dec: np.ndarray
    eot: np.ndarray

    def index(self, month: int, day: int) -> int | None:
        """The row of local date (month, day), or None when the year has no such day."""
        try:
            return self.dates.index((month, day))
        except ValueError:
            return None

    def column(self, hours: float) -> int:
        """The sample nearest to `hours` after local midnight (0 to 24)."""
        return int(round(min(max(hours, 0.0), 24.0) * 60 / self.step))

    def hours(self, k: int) -> float:
        """Clock hours of sample `k` (0 = midnight, 24 = the next one)."""
        return k * self.step / 60

    def tt(self, i: int, hours: float) -> float:
        """TT Julian Date of `hours` past local midnight on day `i`."""
        return float(self.day_tt[i] + hours / 24)

    def at(self, i: int, hours: float) -> tuple[float, float]:
        """(altitude, azimuth) in degrees on day `i` at `hours` past local midnight, interpolated between samples
        (the azimuth along the shorter way round, so it never sweeps through the wrong side of north)."""
        x = min(max(hours, 0.0), 24.0) * 60 / self.step
        k = min(int(x), self.alt.shape[1] - 2)
        f = x - k
        alt = float(self.alt[i, k] + f * (self.alt[i, k + 1] - self.alt[i, k]))
        d = (self.az[i, k + 1] - self.az[i, k] + 180.0) % 360.0 - 180.0
        return alt, float((self.az[i, k] + f * d) % 360.0)


def _altaz(lat: float, ha_h: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Altitude and azimuth (degrees, azimuth clockwise from north) for hour angles in hours and declinations in
    degrees, at latitude `lat` degrees."""
    phi, h, d = np.radians(lat), np.radians(ha_h * 15.0), np.radians(dec_deg)
    alt = np.degrees(np.arcsin(np.clip(np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(h), -1, 1)))
    az = np.degrees(np.arctan2(-np.cos(d) * np.sin(h), np.sin(d) * np.cos(phi) - np.cos(d) * np.cos(h) * np.sin(phi)))
    return alt, az % 360.0


def compute_sky(bodies, obs: Observer, year: int, utc_offset_hours: float, step: int = STEP_MIN) -> SunSky:
    """The `SunSky` of local `year` (local midnight 1 January to local midnight 1 January of the next year, at
    `utc_offset_hours`), sampled every `step` minutes. Two small Skyfield calls and numpy, about 0.05 s. Raises
    Skyfield's EphemerisRangeError when the kernel does not cover the year."""
    earth, sun, _ = bodies
    t0 = day_bounds(CivilDate(year, 1, 1), utc_offset_hours)[0]
    t1 = day_bounds(CivilDate(year + 1, 1, 1), utc_offset_hours)[0]
    n = int(round(t1.tt - t0.tt))
    nodes = ts.tt_jd(t0.tt + np.arange(n + 2))                      # every local midnight, one past the year's end
    ra, dec, _ = earth.at(nodes).observe(sun).apparent().radec(epoch="date")
    ra_h = np.unwrap(ra.hours, period=24.0)                         # continuous across 0 h for the interpolation
    eqeq = nodes.gast - nodes.gmst                                  # equation of the equinoxes, hours
    day = np.arange(n + 1)                                          # node index (fraction of a day after it)

    def sky(tt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hour angle (hours) and declination (degrees) of the Sun at TT Julian Dates `tt` within the year."""
        x = tt - t0.tt
        ra_x = np.interp(x, day, ra_h[:n + 1])
        last = ts.tt_jd(tt).gmst + np.interp(x, day, eqeq[:n + 1]) + obs.lon / 15.0
        return (last - ra_x + 12.0) % 24.0 - 12.0, np.interp(x, day, dec.degrees[:n + 1])

    k = 24 * 60 // step
    grid = t0.tt + np.arange(n)[:, None] + np.arange(k + 1)[None, :] * step / 1440.0
    ha, d = sky(grid.ravel())
    alt, az = _altaz(obs.lat, ha, d)
    # local mean noon: 12:00 at the observer's longitude, as in sun_year.compute_year
    mean_noon = t0.tt + np.arange(n) + 0.5 + (utc_offset_hours - obs.lon / 15.0) / 24.0
    ha_noon, dec_noon = sky(mean_noon)
    dates = []
    for i in range(n):
        c = to_civil(ts.tt_jd(t0.tt + i + 0.5), utc_offset_hours)
        dates.append((c.month, c.day))
    return SunSky(year, utc_offset_hours, step, t0.tt + np.arange(n), dates, alt.reshape(n, k + 1),
                  az.reshape(n, k + 1), dec_noon, ha_noon * 60.0)
