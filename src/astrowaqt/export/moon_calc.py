"""Moon ephemeris for a date range: a daily almanac, the Moon's position at a fixed step, the Moon's events (phases,
perigee and apogee, declination extremes, nodes, lunar eclipses).

Built like `sun_calc` and made of its pieces: the same `Column` and `Table`, the same clocks (`time_cell`,
`dt_cell`, `clock_midnight`, ...), the same positions grid and the same writers. Values stay raw (seconds of day, degrees, kilometres) so every writer can format them its own way.
Days are always the place's local days; the chosen clock only changes how times are shown (see `sun_calc`).

Positions are apparent and topocentric (the Moon's parallax reaches a degree, so the observer's place matters), as
everywhere else. The columns that depend on the centre (RA / Dec, ecliptic, distance, diameter, and in the positions
table the illuminated fraction, phase angle, elongation, magnitude and libration) can be geocentric instead, or both
side by side, as in `sun_calc` (`frames`, `framed`): the rows hold both, the plain key topocentric and key + "_g"
geocentric. The daily table's phase (illuminated fraction, age, elongation) is geocentric, as almanacs give it. The
quantities follow JPL Horizons' observer table (#9 magnitude, #10 illuminated, #13 diameter, #14 libration, #15 the
Sun's selenographic place, #17 the axis, #20 distance, #23 elongation, #24 phase angle, #27 the bright limb, #29
constellation), so a file can be checked against a Horizons run. Rise and set: the upper limb (or the centre) on the
observer's horizon, the semidiameter from the Moon's topocentric distance at each search sample.

Every search is vectorised over a whole stretch of days, as in `sun_calc`: one `find_discrete` per event type,
with the IAU 2000A nutation computed hourly and interpolated (`calc.hourly_nutation`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from skyfield import almanac, eclipselib
from skyfield.api import load_constellation_map, load_constellation_names
from skyfield.errors import EphemerisRangeError
from skyfield.framelib import ecliptic_frame
from skyfield.searchlib import find_maxima, find_minima
from skyfield.toposlib import wgs84

from astrowaqt.core import deltat as D
from astrowaqt.core.crescent import semidiameter
from astrowaqt.core import moon as M
from astrowaqt.core import sun as S
from astrowaqt.core.observer import Observer
from astrowaqt.core.sun import bodies_eph
from astrowaqt.core.timescale import CivilDate, day_bounds, ts, utc_time
from . import calc as C
from . import sun_calc as SC
from .sun_calc import Column, Table, dt_cell, jd_value, time_cell

TABLES = ("daily", "positions", "events")
STEPS = SC.STEPS
FRAME_ITEMS = {"daily": ("radec", "ecl"), "positions": ("ra", "dec", "ecl")}   # see `sun_calc.FRAME_ITEMS`
RA_ITEMS = SC.RA_ITEMS
DAY_SECONDS = SC.DAY_SECONDS
CHUNK_DAYS = {"daily": 366, "positions": 31}    # days searched or sampled at once (memory stays small)
MAX_ROWS = SC.MAX_ROWS
SEARCH_STEP = SC.SEARCH_STEP                    # 30 min: the Moon is up or down for hours (polar grazes aside)
EARTH_RADIUS_KM = 6378.137                      # WGS-84 equatorial radius, for the horizontal parallax
AT = ("0h", "12h", "sunset")                    # daily table: the phase and the geometry at 0h, 12h or sunset
# The daily table's values that depend on the centre (plain key from the place, key + "_g" from the Earth's centre)
DAILY_FRAMED = tuple(k + sfx for sfx in ("", "_g")
                     for k in ("ra", "dec", "elon", "elat", "dist", "diam", "mag", "lib_lon", "lib_lat", "axis"))
# The positions table's values that depend on the centre (see DAILY_FRAMED)
POSITION_FRAMED = ("ra", "dec", "elon", "elat", "dist", "diam", "illum", "phase_angle", "elong", "mag", "lib_lon",
                   "lib_lat", "axis")

# The items of each table: per table, groups of (item key, label). An item can give several columns.
ITEMS = {
    "daily": [
        ("Rise and set", [("moonrise", "Moonrise"), ("transit", "Transit"), ("moonset", "Moonset"),
                          ("rise_set_az", "Rise / set azimuth"), ("transit_alt", "Transit altitude")]),
        ("Phase", [("phase", "Phase name"), ("illum", "Illuminated"), ("age", "Age"), ("elong", "Elongation"),
                   ("events", "Phases, perigee, apogee")]),
        ("Geometry", [("dist", "Distance"), ("diam", "Diameter"), ("hp", "Horizontal parallax"),
                      ("radec", "RA / Dec"), ("ecl", "Ecliptic lon / lat")]),
        ("Face and sky", [("libration", "Libration, axis"), ("colong", "Colongitude"), ("mag", "Magnitude"),
                          ("const", "Constellation")]),
    ],
    "positions": [
        ("Horizon", [("alt", "Altitude"), ("az", "Azimuth"), ("alt_geo", "Airless altitude"),
                     ("airmass", "Air mass")]),
        ("Sky", [("ra", "Right ascension"), ("dec", "Declination"), ("ha", "Hour angle"),
                 ("ecl", "Ecliptic lon / lat"), ("const", "Constellation")]),
        ("Phase", [("illum", "Illuminated"), ("phase_angle", "Phase angle"), ("elong", "Elongation"),
                   ("age", "Age"), ("colong", "Colongitude")]),
        ("Disc", [("dist", "Distance"), ("diam", "Diameter"), ("mag", "Magnitude"), ("limb", "Bright limb angle"),
                  ("libration", "Libration, axis")]),
        ("Earth (geocentric)", [("gha", "Greenwich hour angle"), ("sublunar", "Sublunar point")]),
    ],
    "events": [
        ("Phases", [("phases", "New moon, quarters, full moon")]),
        ("Orbit", [("apsides", "Perigee, apogee"), ("declination", "Farthest north / south"),
                   ("nodes", "Ascending / descending node")]),
        ("Eclipses", [("eclipses", "Lunar eclipses")]),
    ],
}
PRESETS = {
    "daily": {"Basic": ("moonrise", "transit", "moonset", "phase", "illum", "age", "events"),
              "Almanac": ("moonrise", "transit", "moonset", "rise_set_az", "transit_alt", "phase", "illum", "age",
                          "elong", "events", "dist", "diam", "radec", "libration", "colong")},
    "positions": {"Basic": ("alt", "az", "dec", "illum"),
                  "Almanac": ("alt", "az", "alt_geo", "ra", "dec", "ha", "dist", "illum", "diam")},
    "events": {"Basic": ("phases", "apsides"),            # eclipses: Almanac and All (the Eclipse export has more)
               "Almanac": ("phases", "apsides", "declination", "nodes", "eclipses")},
}
for _t, _groups in ITEMS.items():
    PRESETS[_t]["All"] = tuple(k for _g, items in _groups for k, _l in items)

# What each item gives, its units and, where it has one, the number of
# the same quantity in JPL Horizons' observer table (to check a file against a Horizons run).
_LIB = ("Libration: the selenographic longitude (east +) and latitude of the observer, the point of the Moon's "
        "surface at the centre of the disc (Horizons #14), and the position angle of the Moon's north pole from the "
        "disc's north point through east (#17). Degrees.")
_COLONG = ("Colongitude: 90° minus the Sun's selenographic longitude (Horizons #15), where the morning terminator "
           "lies: about 270° at new moon, 0° at first quarter, 90° at full moon, 180° at last quarter.")
_MAG = "Visual magnitude of the whole Moon (Horizons #9): about −12.7 at full moon, −10 at a quarter."
_CONST = "The constellation the Moon is in, seen from here (Horizons #29, IAU boundaries)."
ITEM_TIPS = {
    "daily": {
        "moonrise": "When the Moon's upper limb (or centre, see Rise, set) crosses the horizon, seen from here.",
        "transit": "When the Moon crosses the meridian, highest in the sky.",
        "rise_set_az": "Azimuth of moonrise and moonset, degrees from north through east.",
        "transit_alt": "The Moon's altitude at the transit (with refraction unless Refraction is None).",
        "phase": "Waxing crescent, first quarter, ... from the geocentric phase angle.",
        "illum": "Illuminated fraction of the disc, percent, from the Earth's centre (as almanacs give it).",
        "age": "Days since the last new moon.",
        "elong": "Angle between the Sun and the Moon from the Earth's centre, degrees.",
        "events": "New moon, quarters, full moon (supermoons marked), perigee and apogee falling on that date.",
        "dist": "Distance to the Moon's centre, km (Horizons #20).",
        "diam": "Apparent diameter, arcminutes (Horizons #13).",
        "hp": "Equatorial horizontal parallax: the Earth's radius seen from the Moon, degrees.",
        "radec": "Apparent right ascension and declination (Horizons #2, or #45 with ICRF).",
        "ecl": "Apparent ecliptic longitude and latitude (Horizons #31).",
        "libration": _LIB, "colong": _COLONG, "mag": _MAG, "const": _CONST},
    "positions": {
        "alt": "Altitude of the Moon's centre, with refraction unless Refraction is None (Horizons #4).",
        "az": "Azimuth from north through east (Horizons #4).",
        "alt_geo": "Altitude without refraction, the airless geometric altitude (Horizons #4, airless).",
        "airmass": "Air mass along the line of sight, 1 at the zenith, about 38 at the horizon (Horizons #8); "
                   "blank below the horizon.",
        "ra": "Apparent right ascension (Horizons #2, or #45 with ICRF).",
        "dec": "Apparent declination (Horizons #2, or #45 with ICRF).",
        "ha": "Local hour angle, degrees west of the meridian (Horizons #42).",
        "ecl": "Apparent ecliptic longitude and latitude (Horizons #31).",
        "const": _CONST,
        "illum": "Illuminated fraction of the disc, percent (Horizons #10).",
        "phase_angle": "Angle Sun - Moon - observer, degrees: 0 at full moon, 180 at new moon (Horizons #24).",
        "elong": "Angle between the Sun and the Moon, degrees (Horizons #23).",
        "age": "Days since the last new moon.",
        "colong": _COLONG,
        "dist": "Distance to the Moon's centre, km (Horizons #20).",
        "diam": "Apparent diameter, arcminutes (Horizons #13).",
        "mag": _MAG,
        "limb": "Position angle of the middle of the bright limb, from the disc's north point (Horizons #27 + 180°) "
                "and from the zenith, through east. Degrees.",
        "libration": _LIB,
        "gha": "Greenwich hour angle of the Moon, degrees west, from the Earth's centre.",
        "sublunar": "Where on the Earth the Moon is overhead: latitude and longitude (east +)."},
    "events": {
        "eclipses": "One row per lunar eclipse at greatest eclipse, with its umbral and penumbral magnitude and the "
                    "Moon's altitude here. The contacts, places and pictures are in the Eclipse export."},
}

# Positions table: the daily events that can add rows, (key, label, rows a day on average).
DAY_EVENTS = (("moon_rs", "Moonrise / moonset", 2), ("moon_transit", "Moon transit", 1),
              ("sun_rs", "Sunrise / sunset", 2), ("phases", "Principal phases", 0))


@dataclass
class MoonOptions:
    """What to export and how; filled from the user's choices. `items` are keys of `ITEMS[table]`.
    The fields the Sun export also has mean the same (see `sun_calc.SunOptions`), so its helpers and writers
    take these options too."""
    table: str = "daily"
    items: tuple[str, ...] = PRESETS["daily"]["Basic"]
    at: str = "0h"                        # daily: phase and geometry at 0h or 12h of the clock, or at local sunset
    step_min: int = 10                    # positions: minutes between grid rows; 0 = no grid (event rows only)
    up_only: bool = True                  # positions: only grid rows with the Moon's upper limb above the horizon
    from_s: float = 0.0                   # positions: first grid row, seconds of the chosen clock's day
    to_s: float = DAY_SECONDS             # positions: last grid row at or before this (seconds of day)
    events: tuple[str, ...] = ()          # positions: also a row at each of these daily events (DAY_EVENTS keys)
    geocentric: bool = False              # RA / Dec, ecliptic, distance, ... from the Earth's centre
    both: bool = False                    # ... from the place and from the Earth's centre, side by side
    alt_min: float | None = None          # positions: only grid rows with the shown altitude at least this (degrees)
    alt_max: float | None = None          # positions: ... and at most this (None: no limit)
    j2000: bool = False                   # RA / Dec and ecliptic apparent on ICRF (J2000) axes, not of date
    refraction: bool = True               # altitudes as seen through the air; rise and set on the refracted horizon
    limb: bool = True                     # rise and set: upper limb (True) or centre of the disc on the horizon
    clock: str = "local"                  # local | utc | tt
    seconds: bool = True
    dms: bool = False                     # angles as 12° 20′ 44″ instead of 12.3456°
    ra_hours: bool = True                 # RA as 18h 45m 12s (True) or in degrees
    jd: bool = False                      # add a Julian Date column
    delta_t: bool = False                 # add a ΔT column
    fmt: str = "xlsx"                     # xlsx | csv | txt
    header: bool = True                   # header block (place, settings, sources) above the table
    charts: bool = True                   # Excel, daily table: a Charts sheet


# ---------------------------------------------------------------------------------------- columns
def _libration_columns(at: str) -> list[Column]:
    """The three columns of the "Libration, axis" item; `at` (" at 0h", ...) goes into the headings."""
    return [Column("lib_lon", f"Libration in longitude{at}", "sdeg", 3),
            Column("lib_lat", f"Libration in latitude{at}", "sdeg", 3),
            Column("axis", f"Axis position angle{at}", "deg", 3)]


def columns(opts: MoonOptions) -> list[Column]:
    """The columns of the table `opts` asks for, in table order: the date (or date and time), JD and ΔT when
    asked for, then the ticked items (see `sun_calc.time_first`)."""
    on = set(opts.items)
    alt_lab = "Altitude" if opts.refraction else "Airless altitude"
    out: list[Column] = []
    if opts.table == "daily":
        at = opts.at                                    # "0h", "12h" or "sunset", for the headings
        out.append(Column("date", "Date", "date"))
        spec = [("moonrise", [Column("moonrise", "Moonrise", "time")]),
                ("transit", [Column("transit", "Transit", "time")]),
                ("moonset", [Column("moonset", "Moonset", "time")]),
                ("rise_set_az", [Column("rise_az", "Rise azimuth", "deg", 2),
                                 Column("set_az", "Set azimuth", "deg", 2)]),
                ("transit_alt", [Column("transit_alt", f"Transit {alt_lab.lower()}", "sdeg", 2)]),
                ("phase", [Column("phase", f"Phase at {at}", "text")]),
                ("illum", [Column("illum", f"Illuminated at {at} (%)", "num", 1)]),
                ("age", [Column("age", f"Age at {at} (days)", "num", 2)]),
                ("elong", [Column("elong", f"Elongation at {at}", "deg", 2)]),
                ("events", [Column("events", "Phases, perigee, apogee", "text")]),
                ("dist", SC.framed([Column("dist", f"Distance at {at} (km)", "num", 0)], opts)),
                ("diam", SC.framed([Column("diam", f"Diameter at {at} (′)", "num", 2)], opts)),
                ("hp", [Column("hp", f"Horizontal parallax at {at}", "deg", 4)]),
                ("radec", SC.framed([Column("ra", f"RA at {at}", "ra"), Column("dec", f"Dec at {at}", "sdeg", 4)],
                                    opts)),
                ("ecl", SC.framed([Column("elon", f"Ecliptic longitude at {at}", "deg", 4),
                                   Column("elat", f"Ecliptic latitude at {at}", "sdeg", 4)], opts)),
                ("libration", SC.framed(_libration_columns(f" at {at}"), opts)),
                ("colong", [Column("colong", f"Colongitude at {at}", "deg", 3)]),
                ("mag", SC.framed([Column("mag", f"Magnitude at {at}", "num", 2)], opts)),
                ("const", [Column("const", f"Constellation at {at}", "text")])]
        for key, cols in spec:
            if key in on:
                out += cols
        if opts.jd:
            out.append(Column("jd", f"JD at {at}", "jd"))
        if opts.delta_t:
            out.append(Column("dt", f"ΔT at {at} (s)", "num", 2))
    elif opts.table == "positions":
        out.append(Column("time", "Date and time", "datetime"))
        if opts.events:
            out.append(Column("event", "Event", "text"))
        spec = [("alt", [Column("alt", alt_lab, "sdeg", 4)]), ("az", [Column("az", "Azimuth", "deg", 4)]),
                # without refraction Altitude is already airless: no second, identical column
                ("alt_geo", [Column("alt_geo", "Airless altitude", "sdeg", 4)]
                 if opts.refraction or "alt" not in on else []),
                ("airmass", [Column("airmass", "Air mass", "num", 3)]),
                ("ra", SC.framed([Column("ra", "Right ascension", "ra")], opts)),
                ("dec", SC.framed([Column("dec", "Declination", "sdeg", 4)], opts)),
                ("ha", [Column("ha", "Hour angle (°)", "sdeg", 4)]),
                ("ecl", SC.framed([Column("elon", "Ecliptic longitude", "deg", 4),
                                   Column("elat", "Ecliptic latitude", "sdeg", 4)], opts)),
                ("const", [Column("const", "Constellation", "text")]),
                ("illum", SC.framed([Column("illum", "Illuminated (%)", "num", 2)], opts)),
                ("phase_angle", SC.framed([Column("phase_angle", "Phase angle", "deg", 3)], opts)),
                ("elong", SC.framed([Column("elong", "Elongation", "deg", 3)], opts)),
                ("age", [Column("age", "Age (days)", "num", 3)]),
                ("colong", [Column("colong", "Colongitude", "deg", 3)]),
                ("dist", SC.framed([Column("dist", "Distance (km)", "num", 0)], opts)),
                ("diam", SC.framed([Column("diam", "Diameter (′)", "num", 2)], opts)),
                ("mag", SC.framed([Column("mag", "Magnitude", "num", 2)], opts)),
                ("limb", [Column("limb_n", "Bright limb from north", "deg", 1),
                          Column("limb_z", "Bright limb from zenith", "deg", 1)]),
                ("libration", SC.framed(_libration_columns(""), opts)),
                ("gha", [Column("gha", "Greenwich hour angle", "deg", 4)]),
                ("sublunar", [Column("sub_lat", "Sublunar latitude", "sdeg", 4),
                              Column("sub_lon", "Sublunar longitude", "sdeg", 4)])]
        for key, cols in spec:
            if key in on:
                out += cols
        if opts.jd:
            out.append(Column("jd", "JD", "jd"))
        if opts.delta_t:
            out.append(Column("dt", "ΔT (s)", "num", 2))
    elif opts.table == "events":
        out += [Column("event", "Event", "text"), Column("time", "Date and time", "datetime"),
                Column("alt", f"Moon {alt_lab.lower()} here", "sdeg", 2), Column("az", "Moon azimuth here", "deg", 2),
                Column("detail", "Detail", "text")]
        if opts.jd:
            out.append(Column("jd", "JD", "jd"))
        if opts.delta_t:
            out.append(Column("dt", "ΔT (s)", "num", 2))
    return SC.time_first(out)


def estimate_rows(opts: MoonOptions, n_days: int) -> int:
    """Rows the table will have, roughly (positions: about half the grid when only the Moon-up rows are kept, plus
    the event rows; events: about 130 a year)."""
    if opts.table == "daily":
        return n_days
    years = max(1.0, n_days / 365.25)
    if opts.table == "events":
        return round(135 * years)
    grid = len(SC.grid_seconds(opts))
    if opts.up_only and 1 <= opts.step_min < 1440:
        grid = (grid + 1) // 2
    per_day = {k: n for k, _l, n in DAY_EVENTS}
    return n_days * (grid + sum(per_day.get(k, 0) for k in opts.events))


# ---------------------------------------------------------------------------------------- shared helpers
def moon_searches(bodies, obs: Observer, opts: MoonOptions, lo: float, hi: float, nut,
                  transits: bool = True) -> tuple:
    """(rises, upper transits, sets) of the Moon in [lo, hi] (TT Julian Dates), as sorted numpy arrays (no transits
    searched, an empty array, without `transits`). Rise and set: the upper limb (or the centre) on the observer's
    horizon (`sun_calc.horizon`), the semidiameter taken per sample from the topocentric distance."""
    earth, _, moon = bodies
    v = obs.vantage(earth)
    hz = SC.horizon(obs, opts)

    def is_up(t):
        """1 while the Moon's limb (or centre) is above the horizon at `t`, else 0."""
        nut(t)
        alt, _az, dist = v.at(t).observe(moon).apparent().altaz()
        sd = semidiameter(dist.km) if opts.limb else 0.0
        return (alt.degrees > hz - sd).astype(int)
    rs_t, rs_v = C.discrete(lo, hi, is_up, SEARCH_STEP)
    if not transits:
        return rs_t[rs_v == 1], np.array([]), rs_t[rs_v == 0]
    f_tr = almanac.meridian_transits(bodies_eph(bodies), moon, obs.topos)

    def west(t):
        """`f_tr` with the interpolated nutation (the hour angle needs the sidereal time, hence the nutation)."""
        nut(t)
        return f_tr(t)
    tr_t, tr_v = C.discrete(lo, hi, west, f_tr.step_days)
    return rs_t[rs_v == 1], tr_t[tr_v == 1], rs_t[rs_v == 0]


def new_moons(bodies, lo: float, hi: float) -> np.ndarray:
    """TT Julian Dates of the new moons from a month before `lo` to `hi` (sorted), for the Moon's age. When the month
    before runs off the ephemeris file, from `lo` only (the first days then have no age)."""
    for a in (lo - 31.0, lo):
        try:
            ev = M.phase_events(bodies, ts.tt_jd(a), ts.tt_jd(hi))
            return np.array([float(e.time.tt) for e in ev if e.phase == 0])
        except EphemerisRangeError:
            continue
    return np.array([])


def ages(news: np.ndarray, tt: np.ndarray) -> np.ndarray:
    """Days since the last new moon before each TT (NaN when none is known)."""
    tt = np.asarray(tt, dtype=float)
    if not len(news):
        return np.full(len(tt), np.nan)
    i = np.searchsorted(news, tt, side="right") - 1
    return np.where(i >= 0, tt - news[np.clip(i, 0, None)], np.nan)


def phase_values(bodies, T) -> dict[str, np.ndarray]:
    """The geocentric phase at an array Time: illuminated percent, phase angle (Moon - Sun ecliptic longitude,
    0-360, 180 = full), elongation (degrees between the centres of the Sun and the Moon) and geocentric distance
    (km)."""
    earth, sun, moon = bodies
    eph = bodies_eph(bodies)
    e = earth.at(T)
    m, s = e.observe(moon).apparent(), e.observe(sun).apparent()
    return {"illum": np.asarray(almanac.fraction_illuminated(eph, "moon", T), dtype=float) * 100.0,
            "angle": np.asarray(almanac.moon_phase(eph, T).degrees, dtype=float) % 360.0,
            "elong": np.asarray(m.separation_from(s).degrees, dtype=float),
            "geo_km": np.asarray(m.distance().km, dtype=float)}


_constellations: list = []                   # (map function, abbreviation -> name), loaded on first use


def constellation_names(pos) -> list[str]:
    """The constellation (full IAU name) holding each instant of an apparent position (Skyfield's boundaries of
    1875, precessed): JPL Horizons' #29, which gives the abbreviation."""
    if not _constellations:
        _constellations.append((load_constellation_map(), dict(load_constellation_names())))
    at, names = _constellations[0]
    return [names.get(str(a), str(a)) for a in np.atleast_1d(at(pos))]


def frame_values(T, app, sun_app, geo_app, geo_sun, sfx: str, want: set[str]) -> dict[str, np.ndarray]:
    """The Moon's values that depend on the centre, seen from one centre at the array Time `T`: distance (km),
    diameter (′), illuminated percent, phase angle, elongation, magnitude and, with "libration" or "colong" in
    `want`, the libration, the axis and the colongitude (`core.moon.physical_ephemeris`). Keys get the suffix
    `sfx` ("" from the place, "_g" from the Earth's centre). `app` and `sun_app` are the apparent Moon and Sun seen
    from that centre, `geo_app` and `geo_sun` from the Earth's centre (the Sun's selenographic place needs them)."""
    m_km, s_km = app.position.km, sun_app.position.km
    dist = np.linalg.norm(m_km, axis=0)
    # Moon -> Sun from the two apparent places: their light times differ by 8 minutes, which moves the phase angle
    # by the aberration at most (20″), far below the decimals shown
    i = M.phase_angle(m_km, s_km - m_km)
    out = {"dist": dist, "diam": 2.0 * semidiameter(dist) * 60.0, "illum": (1.0 + np.cos(np.radians(i))) * 50.0,
           "phase_angle": i, "elong": np.asarray(app.separation_from(sun_app).degrees, dtype=float),
           "mag": M.magnitude(i, dist, np.linalg.norm(s_km - m_km, axis=0))}
    if want & {"libration", "colong"}:
        lat, lon, _d = app.frame_latlon(ecliptic_frame)
        ra = app.radec(epoch="date")[0]
        g_lat, g_lon, g_d = geo_app.frame_latlon(ecliptic_frame)
        s_lon = geo_sun.frame_latlon(ecliptic_frame)[1]
        pe = M.physical_ephemeris(T, lon.radians, lat.radians, ra.radians, dist, g_lon.radians, g_lat.radians,
                                  g_d.km, s_lon.radians, geo_sun.distance().km)
        out.update(lib_lon=pe.lib_lon, lib_lat=pe.lib_lat, axis=pe.axis, colong=pe.colong)
    return {k + sfx: v for k, v in out.items()}


def bright_limb(sun_ra_h, sun_dec, moon_ra_h, moon_dec, ha_deg, lat: float) -> tuple[np.ndarray, np.ndarray]:
    """Position angle of the middle of the Moon's bright limb (degrees, 0-360): measured from the north point of
    the disc through east (Meeus, Astronomical Algorithms 48.5), and from the zenith (that angle minus the
    parallactic angle, Meeus 14.1). RA in hours, the rest in degrees, of date."""
    a0, d0 = np.radians(np.asarray(sun_ra_h) * 15.0), np.radians(sun_dec)
    a, d = np.radians(np.asarray(moon_ra_h) * 15.0), np.radians(moon_dec)
    chi = np.degrees(np.arctan2(np.cos(d0) * np.sin(a0 - a),
                                np.sin(d0) * np.cos(d) - np.cos(d0) * np.sin(d) * np.cos(a0 - a))) % 360.0
    h, phi = np.radians(ha_deg), math.radians(lat)
    q = np.degrees(np.arctan2(np.sin(h), math.tan(phi) * np.cos(d) - np.sin(d) * np.cos(h)))
    return chi, (chi - q) % 360.0


def day_events(bodies, lo: float, hi: float) -> list[tuple[float, str]]:
    """The principal phases, perigees and apogees in [lo, hi] (TT Julian Dates), as (TT, words) in time order; a
    full moon near perigee or apogee says "(supermoon)" or "(micromoon)"."""
    out = []
    for e in M.phase_events(bodies, ts.tt_jd(lo), ts.tt_jd(hi)):
        words = M.QUARTERS[e.phase]
        if e.phase == 2:
            kind = M.distance_words(e.distance_km, 180.0)
            words += f" ({kind})" if kind in ("supermoon", "micromoon") else ""
        out.append((float(e.time.tt), words))
    out += [(tt, name) for tt, name, _km in apsides(bodies, lo, hi)]
    return sorted(out)


def apsides(bodies, lo: float, hi: float) -> list[tuple[float, str, float]]:
    """Perigees and apogees in [lo, hi]: (TT, "Perigee" or "Apogee", geocentric distance in km)."""
    earth, _, moon = bodies

    def dist(t):
        """Geocentric distance of the Moon, km."""
        return earth.at(t).observe(moon).distance().km
    dist.step_days = 1.0                       # the distance has one minimum and one maximum in 27.6 days
    out = []
    for fn, name in ((find_minima, "Perigee"), (find_maxima, "Apogee")):
        t_, v_ = fn(ts.tt_jd(lo - 2), ts.tt_jd(hi + 2), dist)
        out += [(float(t), name, float(x)) for t, x in zip(np.atleast_1d(t_.tt), np.atleast_1d(v_))
                if lo <= float(t) < hi]
    return sorted(out)


def _time_words(tt: float, row: CivilDate, opts: MoonOptions, offset_h: float) -> str:
    """"14:32" (or with seconds) on the chosen clock, with " +1d" / " -1d" when it falls on another date than the
    row's."""
    sec, shift = time_cell(tt, row, opts.clock, offset_h)
    return SC.hms(sec, opts.seconds) + (f" {shift:+d}d" if shift else "")


def _centre_values(bodies, obs: Observer, T, opts: MoonOptions, want: set[str]) -> dict:
    """Everything that depends on the centre, from the place (plain keys) and from the Earth's centre (keys +
    "_g"), at the array Time `T` (its nutation already set): RA / Dec and ecliptic as the options ask (of date or
    ICRF), and `frame_values`. NaN for the libration when it is not wanted. "colong" is the colongitude (the same
    from both centres); "_app", "_gapp" and "_sapp" are the apparent Moon from the place and from the Earth's centre
    and the apparent Sun from the place (the positions table uses them)."""
    earth, sun, moon = bodies
    v = obs.vantage(earth)
    app, gapp = v.at(T).observe(moon).apparent(), earth.at(T).observe(moon).apparent()
    sapp, gsun = v.at(T).observe(sun).apparent(), earth.at(T).observe(sun).apparent()
    out = {"_app": app, "_gapp": gapp, "_sapp": sapp}
    nan = np.full(len(T.tt), np.nan)
    for sfx, a, s in (("", app, sapp), ("_g", gapp, gsun)):
        ra, dec = SC.radec(a, opts)
        elon, elat = SC.ecliptic(a, opts)
        out.update({"ra" + sfx: ra, "dec" + sfx: dec, "elon" + sfx: elon, "elat" + sfx: elat,
                    **{k + sfx: nan for k in ("lib_lon", "lib_lat", "axis")}})
        out.update(frame_values(T, a, s, gapp, gsun, sfx, want))
    out["colong"] = out.pop("colong_g", nan)           # the Sun's selenographic place is geocentric either way
    return out


# ---------------------------------------------------------------------------------------- daily
def _daily_chunk(obs: Observer, opts: MoonOptions, days: list[CivilDate], offs: list[float], bodies) -> list[dict]:
    """The daily rows of consecutive days, all computed (the writers show the ticked columns). Raw TT Julian Dates
    of the events are kept under "_tt_<event>" keys (the positions table's event rows use them)."""
    earth, sun, moon = bodies
    v = obs.vantage(earth)
    n = len(days)
    bnd = [day_bounds(d, off) for d, off in zip(days, offs)]
    t0s = np.array([float(a.tt) for a, _b in bnd])
    t1s = np.array([float(b.tt) for _a, b in bnd])
    lo, hi = t0s[0] - 0.1, t1s[-1] + 0.1
    nut = C.hourly_nutation(lo - 1.0, hi + 1.0)
    rises, ups, sets = moon_searches(bodies, obs, opts, lo, hi, nut)
    news = new_moons(bodies, lo, hi)

    rows: list[dict] = []
    for k in range(n):
        a, b = t0s[k], t1s[k]
        rows.append({"_tt_moonrise": SC.first_in(rises, a, b), "_tt_transit": SC.first_in(ups, a, b),
                     "_tt_moonset": SC.first_in(sets, a, b)})

    # the instant of the phase and geometry columns: 0h or 12h of the row's date on the chosen clock, or sunset
    if opts.at == "sunset":
        sunsets = SC.sun_rise_set(bodies, obs, opts, t0s, t1s, lo, hi, nut)[1]
        at_tt = [SC.last_in(sunsets, a, b) for a, b in zip(t0s, t1s)]
    else:
        half = 0.5 if opts.at == "12h" else 0.0
        at_tt = [SC.clock_midnight(d, opts.clock, off) + half for d, off in zip(days, offs)]
    have = np.array([x is not None for x in at_tt])
    at_arr = np.array([x if x is not None else (a + b) / 2 for x, a, b in zip(at_tt, t0s, t1s)])
    T = ts.tt_jd(at_arr)
    nut(T)
    cv = _centre_values(bodies, obs, T, opts, set(opts.items))
    ph = phase_values(bodies, T)
    age = ages(news, at_arr)
    dts = np.asarray(T.delta_t, dtype=float)
    # the frame-free extras: the colongitude (the Sun's selenographic place) and the constellation (from here)
    const = constellation_names(cv["_app"]) if "const" in opts.items else [None] * n

    ev_at: dict[tuple, float] = {}                     # (event, day index) -> altitude or azimuth
    for key, what in (("moonrise", "az"), ("moonset", "az"), ("transit", "alt")):
        idx = [k for k in range(n) if rows[k][f"_tt_{key}"] is not None]
        if idx:
            Te = ts.tt_jd(np.array([rows[k][f"_tt_{key}"] for k in idx]))
            nut(Te)
            ae = v.at(Te).observe(moon).apparent()
            if what == "az":
                vals = ae.altaz()[1].degrees
            else:
                vals = ae.altaz()[0].degrees
                vals = S.refract_deg(vals, obs.temperature_c, obs.pressure_hpa) if opts.refraction else vals
            ev_at.update({(key, k): float(vals[i]) for i, k in enumerate(idx)})

    want_events = "events" in opts.items
    events = day_events(bodies, lo, hi) if want_events else []
    for k, (d, off) in enumerate(zip(days, offs)):
        r = rows[k]
        r["date"] = d
        for key in ("moonrise", "transit", "moonset"):
            r[key] = time_cell(r[f"_tt_{key}"], d, opts.clock, off)
        r["rise_az"], r["set_az"] = ev_at.get(("moonrise", k)), ev_at.get(("moonset", k))
        r["transit_alt"] = ev_at.get(("transit", k))
        r["events"] = " · ".join(f"{w} {_time_words(tt, d, opts, off)}" for tt, w in events
                                 if t0s[k] <= tt < t1s[k]) or None
        if have[k]:
            r.update({key: SC.num_cell(cv[key][k]) for key in DAILY_FRAMED})
            r.update({"phase": M.phase_name(float(ph["angle"][k])), "illum": float(ph["illum"][k]),
                      "age": SC.num_cell(age[k]), "elong": float(ph["elong"][k]),
                      "hp": math.degrees(math.asin(EARTH_RADIUS_KM / float(ph["geo_km"][k]))),
                      "colong": SC.num_cell(cv["colong"][k]), "const": const[k],
                      "jd": jd_value(float(at_arr[k]), opts.clock), "dt": float(dts[k]), "_tt_at": float(at_arr[k])})
        else:                                          # no sunset (midnight Sun, polar night): nothing to show
            r.update({key: None for key in ("phase", "illum", "age", "elong", "hp", "colong", "const", "jd", "dt",
                                            "_tt_at", *DAILY_FRAMED)})
    return rows


def compute_daily(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
                  opts: MoonOptions, progress=None, cancelled=None) -> list[dict]:
    """Daily rows from `start` to `end` inclusive (see `_daily_chunk`). Raises InterruptedError on cancel."""
    obs = setup.observer(site)
    days = list(C.iter_days(start, end))
    out: list[dict] = []
    for chunk in SC.chunks(days, ephemeris, CHUNK_DAYS["daily"]):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        offs = [offset_for(CivilDate(d.year, d.month, d.day, 12))[0] for d in chunk]
        m = len(chunk) // 2
        mid = CivilDate(chunk[m].year, chunk[m].month, chunk[m].day, 12)
        bodies = ephemeris.bodies(utc_time(mid, offs[m]))
        out += _daily_chunk(obs, opts, chunk, offs, bodies)
        if progress:
            progress(len(out), len(days))
    return out


# ---------------------------------------------------------------------------------------- positions
def _day_events(obs: Observer, opts: MoonOptions, days: list[CivilDate], ephemeris,
                offset_for) -> tuple[list[float], list[str], list[float]]:
    """The chosen daily events (`opts.events`) of consecutive local days: (TT Julian Dates, names, the UTC offset
    of each event's local day), in time order. An event that does not occur on a day is left out."""
    offs = [offset_for(CivilDate(d.year, d.month, d.day, 12))[0] for d in days]
    bnd = [day_bounds(d, off) for d, off in zip(days, offs)]
    starts = np.array([float(x.tt) for x, _y in bnd])
    ends = np.array([float(y.tt) for _x, y in bnd])
    a, b = float(starts[0]), float(ends[-1])
    on = set(opts.events)
    m = len(days) // 2
    bodies = ephemeris.bodies(utc_time(CivilDate(days[m].year, days[m].month, days[m].day, 12), offs[m]))
    found: dict[tuple[float, str], None] = {}             # (tt, name) without duplicates
    nut = C.hourly_nutation(a - 1.0, b + 1.0)
    if on & {"moon_rs", "moon_transit"}:
        rises, ups, sets = moon_searches(bodies, obs, opts, a, b, nut)
        lists = ([(rises, "Moonrise"), (sets, "Moonset")] if "moon_rs" in on else []) + \
            ([(ups, "Moon transit")] if "moon_transit" in on else [])
        for times, name in lists:
            found.update({(float(t), name): None for t in times})
    if "sun_rs" in on:
        rises, sets, _h = SC.sun_rise_set(bodies, obs, opts, starts, ends, a, b, nut)
        for times, name in ((rises, "Sunrise"), (sets, "Sunset")):
            found.update({(float(t), name): None for t in times})
    if "phases" in on:
        for e in M.phase_events(bodies, ts.tt_jd(a), ts.tt_jd(b)):
            found[(float(e.time.tt), M.QUARTERS[e.phase])] = None
    ev = sorted((tt, name) for tt, name in found if a <= tt < b)
    tts = [tt for tt, _n in ev]
    day_off = [offs[max(0, int(np.searchsorted(starts, tt, side="right")) - 1)] for tt in tts]
    return tts, [n for _t, n in ev], day_off


def compute_positions(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
                      opts: MoonOptions, progress=None, cancelled=None) -> list[dict]:
    """One row per grid sample (every `opts.step_min` minutes of the chosen clock from `from_s` to `to_s`; with
    `up_only`, only while the Moon's upper limb is above the horizon) and one per chosen daily event (always kept),
    in time order. Raises InterruptedError on cancel."""
    obs = setup.observer(site)
    days = list(C.iter_days(start, end))
    hz = SC.horizon(obs, opts)
    out: list[dict] = []
    done = 0
    for chunk in SC.chunks(days, ephemeris, CHUNK_DAYS["positions"]):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        g_tt, labels = SC.grid_instants(chunk, opts, offset_for)
        e_tt, e_names, e_offs = (_day_events(obs, opts, chunk, ephemeris, offset_for)
                                 if opts.events else ([], [], []))
        n_grid = len(g_tt)
        tt = np.concatenate([np.asarray(g_tt, dtype=float), np.asarray(e_tt, dtype=float)])
        done += len(chunk)
        if len(tt):
            out += _position_rows(obs, opts, ephemeris, tt, n_grid, labels, e_names, e_offs, hz)
        if progress:
            progress(done, len(days))
    return out


def _position_rows(obs: Observer, opts: MoonOptions, ephemeris, tt: np.ndarray, n_grid: int, labels: list,
                   e_names: list[str], e_offs: list[float], hz: float) -> list[dict]:
    """The rows for the instants `tt` (TT Julian Dates): the first `n_grid` are grid samples labelled by `labels`,
    the rest events named by `e_names`. One vectorised Skyfield call for all of them; rows in time order."""
    bodies = ephemeris.bodies(ts.tt_jd(float(tt[len(tt) // 2])))
    earth, sun, moon = bodies
    nut = C.hourly_nutation(float(tt.min()), float(tt.max()))
    T = ts.tt_jd(tt)
    nut(T)
    v = obs.vantage(earth)
    alt_g, _az, dist_v = v.at(T).observe(moon).apparent().altaz()
    alt_g = alt_g.degrees
    alt = S.refract_deg(alt_g, obs.temperature_c, obs.pressure_hpa) if opts.refraction else alt_g
    keep = np.ones(len(tt), dtype=bool)
    if opts.up_only and opts.step_min < 1440:              # the grid only: event rows are always kept
        keep[:n_grid] = (alt_g + semidiameter(dist_v.km) > hz)[:n_grid]
    keep[:n_grid] &= SC.altitude_ok(alt, opts)[:n_grid]
    idx = np.flatnonzero(keep)
    if not len(idx):
        return []
    # everything else only for the rows kept (with "Moon up only", about half of them)
    tk = tt[idx]
    T = ts.tt_jd(tk)
    nut(T)
    on = set(opts.items)
    val = _centre_values(bodies, obs, T, opts, on)
    app = val["_app"]
    alt_g, az, _d = app.altaz()
    alt_g, az = alt_g.degrees, az.degrees
    alt_r = S.refract_deg(alt_g, obs.temperature_c, obs.pressure_hpa)
    alt = alt_r if opts.refraction else alt_g
    ha = (app.hadec()[0].hours * 15.0 + 180.0) % 360.0 - 180.0
    news = new_moons(bodies, float(tk.min()), float(tk.max()) + 1.0)
    age = ages(news, tk)
    # the bright limb from the topocentric places of date of both bodies, as the observer sees them
    s_ra, s_dec, _ = val["_sapp"].radec(epoch="date")
    m_ra, m_dec, _ = app.radec(epoch="date")
    limb_n, limb_z = bright_limb(s_ra.hours, s_dec.degrees, m_ra.hours, m_dec.degrees, ha, obs.lat)
    am = SC.airmass(alt_r)
    gapp = val["_gapp"]
    gha = (T.gast - gapp.radec(epoch="date")[0].hours) * 15.0 % 360.0      # of date, like the sidereal time
    sub = wgs84.subpoint_of(gapp) if "sublunar" in on else None
    const = constellation_names(app) if "const" in on else None
    dts = np.asarray(T.delta_t, dtype=float) if opts.delta_t else None
    framed = [k + sfx for sfx in ("", "_g") for k in POSITION_FRAMED]
    rows = []
    for n, i in enumerate(idx):
        if i < n_grid:
            label, event = labels[i], ""
        else:
            j = i - n_grid
            label, event = dt_cell(float(tt[i]), opts.clock, e_offs[j]), e_names[j]
        r = {"time": label, "event": event, "_tt": float(tt[i]), "alt": float(alt[n]), "az": float(az[n]),
             "alt_geo": float(alt_g[n]), "airmass": SC.num_cell(am[n]), "ha": float(ha[n]),
             "age": SC.num_cell(age[n]), "colong": SC.num_cell(val["colong"][n]),
             "limb_n": float(limb_n[n]), "limb_z": float(limb_z[n]), "gha": float(gha[n]),
             "sub_lat": float(sub.latitude.degrees[n]) if sub is not None else None,
             "sub_lon": float(sub.longitude.degrees[n]) if sub is not None else None,
             "const": const[n] if const is not None else None,
             **{k: SC.num_cell(val[k][n]) for k in framed}}
        if opts.jd:
            r["jd"] = jd_value(float(tt[i]), opts.clock)
        if dts is not None:
            r["dt"] = float(dts[n])
        rows.append(r)
    rows.sort(key=lambda r: r["_tt"])                      # stable: a grid row before an event at the same instant
    return rows


# ---------------------------------------------------------------------------------------- events
def compute_events(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
                   opts: MoonOptions, progress=None, cancelled=None) -> list[dict]:
    """The Moon's events from local midnight of `start` to local midnight after `end`, in time order, each with the
    Moon's altitude and azimuth at the place then. Raises InterruptedError on cancel."""
    obs = setup.observer(site)
    on = set(opts.items)
    off_a = offset_for(CivilDate(start.year, start.month, start.day, 12))[0]
    off_b = offset_for(CivilDate(end.year, end.month, end.day, 12))[0]
    a = float(day_bounds(start, off_a)[0].tt)
    b = float(day_bounds(end, off_b)[1].tt)
    found: list[tuple[float, str, str]] = []          # (TT, event, detail)
    steps, step = 6, [0]

    def tick() -> None:
        """One of the `steps` stages finished: check for cancel, report progress."""
        step[0] += 1
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        if progress:
            progress(step[0], steps)

    bodies = ephemeris.bodies(ts.tt_jd((a + b) / 2))
    earth, _, moon = bodies
    if "phases" in on:
        for e in M.phase_events(bodies, ts.tt_jd(a), ts.tt_jd(b)):
            kind = M.distance_words(e.distance_km, 180.0) if e.phase == 2 else ""
            extra = f" · {kind}" if kind in ("supermoon", "micromoon") else ""
            found.append((float(e.time.tt), M.QUARTERS[e.phase], f"Earth – Moon {e.distance_km:,.0f} km{extra}"))
    tick()
    if "apsides" in on:
        found += [(tt, name, f"Earth – Moon {km:,.0f} km") for tt, name, km in apsides(bodies, a, b)]
    tick()
    if "declination" in on:
        def dec(t):
            """The Moon's geocentric declination of date, degrees."""
            return earth.at(t).observe(moon).apparent().radec(epoch="date")[1].degrees
        dec.step_days = 1.0                           # one maximum and one minimum in 27.3 days
        for fn, name in ((find_maxima, "Farthest north"), (find_minima, "Farthest south")):
            t_, v_ = fn(ts.tt_jd(a - 2), ts.tt_jd(b + 2), dec)
            found += [(float(t), name, f"Geocentric declination {float(x):+.3f}°")
                      for t, x in zip(np.atleast_1d(t_.tt), np.atleast_1d(v_))]
    tick()
    if "nodes" in on:
        def north(t):
            """1 while the Moon is north of the ecliptic of date (geocentric), else 0."""
            lat = SC.ecliptic(earth.at(t).observe(moon).apparent(), MoonOptions())[1]
            return (lat > 0).astype(int)
        north.step_days = 1.0                         # the Moon crosses the ecliptic every 13.6 days
        t_, v_ = almanac.find_discrete(ts.tt_jd(a), ts.tt_jd(b), north)
        found += [(float(t), "Ascending node" if int(x) else "Descending node",
                   "Moon crosses the ecliptic " + ("northward" if int(x) else "southward"))
                  for t, x in zip(np.atleast_1d(t_.tt), np.atleast_1d(v_))]
    tick()
    if "eclipses" in on:
        kernel = ephemeris.kernel_for(ts.tt_jd((a + b) / 2))   # the eclipse search reads the raw kernel segments
        t_, codes, det = eclipselib.lunar_eclipses(ts.tt_jd(a), ts.tt_jd(b), kernel)
        for i, t in enumerate(np.atleast_1d(t_.tt)):
            found.append((float(t), f"{eclipselib.LUNAR_ECLIPSES[int(codes[i])]} lunar eclipse",
                          f"greatest eclipse · umbral magnitude {float(det['umbral_magnitude'][i]):.3f}, "
                          f"penumbral {float(det['penumbral_magnitude'][i]):.3f} · contacts in the Eclipse export"))
    tick()
    found = sorted((f for f in found if a <= f[0] < b), key=lambda f: f[0])
    out: list[dict] = []
    if found:
        T = ts.tt_jd(np.array([f[0] for f in found]))
        bodies = ephemeris.bodies(T[len(found) // 2])
        app = obs.vantage(bodies[0]).at(T).observe(bodies[2]).apparent()
        alt = app.altaz()[0].degrees
        alt = S.refract_deg(alt, obs.temperature_c, obs.pressure_hpa) if opts.refraction else alt
        az = app.altaz()[1].degrees
        for i, (tt, name, detail) in enumerate(found):
            off = offset_for(dt_cell(tt, "utc", 0.0)[0])[0]
            out.append({"event": name, "time": dt_cell(tt, opts.clock, off), "alt": float(alt[i]),
                        "az": float(az[i]), "detail": detail, "jd": jd_value(tt, opts.clock),
                        "dt": float(ts.tt_jd(tt).delta_t), "_tt": tt})
    tick()
    return out


def positions_rows_text(opts: MoonOptions) -> str:
    """The positions table's rows in words, for the header block: the grid and its window, then the events."""
    a, b = SC.hms(opts.from_s, False), SC.hms(min(opts.to_s, DAY_SECONDS - 60), False)
    if opts.step_min <= 0:
        grid = ""
    elif opts.step_min >= 1440:
        grid = f"every day at {a}"
    else:
        whole = opts.from_s <= 0 and opts.to_s >= DAY_SECONDS
        grid = f"every {opts.step_min} min" + ("" if whole else f" from {a} to {b}")
        if opts.up_only:
            grid += ", Moon above the horizon only"
    names = [lab.lower() for k, lab, _n in DAY_EVENTS if k in opts.events]
    ev = ("at " + ", ".join(names)) if names else ""
    return "; ".join(p for p in (grid, ev) if p) or "none"


TITLES = {"daily": "Moon almanac", "positions": "Moon positions", "events": "Moon events"}


def header_lines(site: C.Site, setup: C.Setup, opts: MoonOptions, start: CivilDate, end: CivilDate,
                 zone: str, eph_name: str, ts_source: str) -> list[tuple[str, str]]:
    """The header block: place, period, clock, the reference settings, the table's own notes and the sources."""
    obs = setup.observer(site)
    clock = {"local": f"Local time ({zone})", "utc": "UTC (UT1 outside 1972 – the Earth-rotation data)",
             "tt": "Terrestrial Time (TT)"}[opts.clock]
    centre = "Topocentric and geocentric" if opts.both else "Geocentric" if opts.geocentric else "Topocentric"
    what = ("RA / Dec, ecliptic, distance, diameter, phase, magnitude and libration" if opts.table == "positions"
            else "RA / Dec, ecliptic, distance, diameter, magnitude and libration")
    ref = ([f"{centre} {what}", "apparent on ICRF (J2000) axes" if opts.j2000 else "true equator and equinox of date"]
           if opts.table in ("daily", "positions") else [])
    ref.append(f"refraction {setup.temperature_c:g} °C, {setup.pressure_hpa:g} hPa" if opts.refraction
               else "no refraction")
    rise = (f"{'upper limb' if opts.limb else 'centre'} of the Moon at {SC.horizon(obs, opts):.4f}° "
            f"(refraction {obs.refraction_deg if opts.refraction else 0:.4f}° + dip {obs.dip_deg:.4f}°"
            f" + terrestrial refraction {obs.terrestrial_deg if opts.refraction else 0:.4f}°), "
            "topocentric (parallax included)")
    lines = [("Place", f"{site.name}" + (f", {site.country}" if site.country else "")
              + f" · {site.lat:.6f}, {site.lon:.6f} · height {obs.height_m:g} m"),
             ("Period", f"{start.year:04d}-{start.month:02d}-{start.day:02d} to "
                        f"{end.year:04d}-{end.month:02d}-{end.day:02d}"),
             ("Times", clock + ("" if opts.seconds else ", rounded to the minute")),
             ("Reference", " · ".join(ref)),
             ("Rise and set", rise)]
    if opts.table == "daily":
        at = {"0h": "0h of each date on the chosen clock", "12h": "12h of each date on the chosen clock",
              "sunset": "local sunset of each date"}[opts.at]
        lines.append(("Phase, geometry", f"at {at}; illuminated fraction, age and elongation geocentric"))
    if opts.table == "positions":
        lines.append(("Rows", positions_rows_text(opts)))
        lines.append(("Bright limb", "position angle of the middle of the bright limb, from the disc's north point "
                                     "(or from the zenith) through east"))
        if "sublunar" in opts.items or "gha" in opts.items:
            lines.append(("Earth", "Greenwich hour angle and sublunar point (geodetic, WGS-84) from the Earth's "
                                   "centre, equator of date"))
    if opts.table in ("daily", "positions"):
        on = set(opts.items)
        if on & {"libration", "colong"}:
            lines.append(("Libration", "the selenographic longitude (east +) and latitude of the observer, the "
                                       "position angle of the Moon's axis from the disc's north point through east, "
                                       "and the colongitude (90° − the Sun's selenographic longitude): Meeus, "
                                       "Astronomical Algorithms ch. 53, within 0.03° of JPL Horizons"))
        if "mag" in on:
            lines.append(("Magnitude", "V = 0.23 + 5 log10(r Δ) + 0.026 |i| + 4·10⁻⁹ i⁴ (Allen's phase law; r, Δ in "
                                       "au, i the phase angle)"))
        if "const" in on:
            lines.append(("Constellation", "IAU boundaries (1875), the Moon as seen from here"))
    lines.append(("Sources", f"JPL {eph_name or 'DE44x'} · ΔT: {ts_source}"))
    return lines


def compute(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
            opts: MoonOptions, zone: str = "", ts_source: str = "", progress: Callable[[int, int], None] | None = None,
            cancelled: Callable[[], bool] | None = None) -> Table:
    """The table `opts.table` for the days from `start` to `end` inclusive. `offset_for(local noon)` -> (UTC offset
    in hours, kind), as for `calc.compute`. Raises InterruptedError on cancel and Skyfield / ephemeris errors when
    the dates are not covered."""
    fn = {"daily": compute_daily, "positions": compute_positions, "events": compute_events}[opts.table]
    rows = fn(site, setup, start, end, ephemeris, offset_for, opts, progress, cancelled)
    try:
        eph = ephemeris.coverage_for(utc_time(start, 0)).path.name
    except Exception:  # noqa: BLE001 - informative only
        eph = ""
    title = f"{TITLES[opts.table]} – {site.name}" + (f", {site.country}" if site.country else "")
    return Table(opts.table, title, columns(opts), rows,
                 header_lines(site, setup, opts, start, end, zone, eph, ts_source or D.data_origin()))
