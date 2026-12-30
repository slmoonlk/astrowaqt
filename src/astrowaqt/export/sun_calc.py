"""Sun ephemeris for a date range: a daily almanac, the Sun's position at a fixed step, or the year's events.

Pure calculation, like `calc` for the prayer times: no GUI and no file code. Each table comes back as a `Table`:
the columns the user chose (`Column`) and one dict per row (column key -> raw value), written
as Excel, CSV or fixed-width text. Values stay raw (seconds of day, degrees, hours) so every writer can format them
its own way.

Days are always the place's local calendar days (the caller gives the zone offset per day, like `calc.compute`);
the chosen clock (local, UTC or TT) only changes how times are shown, so an event shown in UTC may fall on the day
before or after its row (marked +1d / -1d by the writers). The positions table is the exception: its grid follows
the chosen clock (every 10 minutes of UTC, say), between a From and a To time of that clock. It can also add a row at
each of the day's Sun events (sunrise, the twilights, the prayer times, ...), merged with the grid in time order.
The Moon's rise, transit and set are not among them: the Moon export has those (and its crescent table the Sun at
moonset).

Frames: altitude, azimuth, hour angle, apparent solar time and the shadow are always seen from the place
(topocentric); the Greenwich hour angle, the equation of time and the subsolar point always from the Earth's centre
(geocentric, equator of date). RA / Dec, ecliptic, distance and diameter can be either, or both side by side: the
rows always hold both (the plain key topocentric, the key + "_g" geocentric) and `columns` picks, with the frame in
each heading (`Column.frame`). The quantities follow JPL Horizons' observer table where it has them (#2 apparent
RA / Dec, #4 Az / El, #20 range, #31 ecliptic, #34 local apparent solar time, #42 hour angle, #45 inertial apparent
RA / Dec for the ICRF choice), so a file can be checked against a Horizons run.

Every search is vectorised over a whole stretch of days, as in `calc._compute_range`: one `find_discrete` per
event type over up to a year, with the IAU 2000A nutation computed hourly and interpolated (`calc.hourly_nutation`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from skyfield import almanac
from skyfield.framelib import ecliptic_frame, ecliptic_J2000_frame
from skyfield.toposlib import wgs84
from skyfield.searchlib import find_maxima, find_minima

from astrowaqt.core import deltat as D
from astrowaqt.core import sun as S
from astrowaqt.core.observer import Observer
from astrowaqt.core.prayer import shown_name
from astrowaqt.core.sun_year import compute_year
from astrowaqt.core.timescale import CivilDate, day_bounds, jd, to_civil, ts, utc_time
from . import calc as C

TABLES = ("daily", "positions", "events")
CLOCKS = ("local", "utc", "tt")
STEPS = (0, 1, 5, 10, 30, 60, 1440)                    # minutes between rows of the positions table (0: no grid, events only)
DAY_SECONDS = 86400.0
CHUNK_DAYS = {"daily": 366, "positions": 31}    # days searched or sampled at once (memory stays small)
TWILIGHT = (("civil", 6.0), ("nautical", 12.0), ("astro", 18.0))   # Sun centre this far below the horizon
MAX_ROWS = {"xlsx": 200_000, "csv": 1_000_000, "txt": 1_000_000}   # Excel gets slow to open well before its 1 M rows
SEARCH_STEP = 1 / 48                            # days: 30 min, far shorter than any rise-to-set or twilight gap

# The items of each table: per table, groups of (item key, label). An item can give several columns.
ITEMS = {
    "daily": [
        ("Rise and set", [("sunrise", "Sunrise"), ("noon", "Solar noon"), ("sunset", "Sunset"),
                          ("day_len", "Day length"), ("rise_set_az", "Rise / set azimuth")]),
        ("Twilight (begins / ends)", [("civil", "Civil"), ("nautical", "Nautical"), ("astro", "Astronomical"),
                                      ("night_len", "Night length")]),
        ("At solar noon", [("noon_alt", "Altitude"), ("shadow", "Shadow ratio"), ("dec", "Declination"),
                           ("eot", "Equation of time")]),
        ("Geometry", [("dist", "Distance"), ("diam", "Diameter"), ("radec", "RA / Dec at 0h"),
                      ("ecl", "Ecliptic longitude at 0h")]),
    ],
    "positions": [
        ("Horizon", [("alt", "Altitude"), ("az", "Azimuth"), ("alt_geo", "Airless altitude"),
                     ("airmass", "Air mass")]),
        ("Sky", [("ra", "Right ascension"), ("dec", "Declination"), ("ha", "Hour angle"),
                 ("ecl", "Ecliptic lon / lat"), ("dist", "Distance")]),
        ("Time", [("solar_time", "Apparent solar time"), ("eot", "Equation of time")]),
        ("Ground", [("shadow", "Shadow ratio"), ("shadow_beyond", "Shadow beyond noon"),
                    ("shadow_az", "Shadow direction")]),
        ("Earth (geocentric)", [("gha", "Greenwich hour angle"), ("subsolar", "Subsolar point")]),
    ],
    "events": [
        ("Seasons", [("seasons", "Equinoxes and solstices"), ("apsides", "Perihelion, aphelion")]),
        ("Overhead", [("zenith", "Zenith passages here")]),
        ("Extremes", [("sun_times", "Earliest / latest sunrise and sunset"), ("day_extremes", "Longest / shortest day")]),
    ],
}
PRESETS = {
    "daily": {"Basic": ("sunrise", "noon", "sunset", "day_len", "astro", "noon_alt", "dec", "eot"),
              "Almanac": ("sunrise", "noon", "sunset", "day_len", "rise_set_az", "civil", "nautical", "astro",
                          "noon_alt", "dec", "eot", "dist", "diam", "radec")},
    "positions": {"Basic": ("alt", "az", "dec", "shadow"),
                  "Almanac": ("alt", "az", "alt_geo", "ra", "dec", "ha", "dist", "solar_time", "eot")},
    "events": {"Basic": ("seasons", "apsides", "zenith"),
               "Almanac": ("seasons", "apsides", "zenith", "sun_times", "day_extremes")},
}
for _t, _groups in ITEMS.items():
    PRESETS[_t]["All"] = tuple(k for _g, items in _groups for k, _l in items)

# Positions, "Prayer check": the Sun at each prayer time and the day's anchors, no grid. It shows how far below the
# horizon the Sun really is at Fajr and Isha, and the shadow at Asr (shadow beyond noon = 1 for Asr I, 2 for Asr II).
# Refraction is on because the prayer rules use the refracted Sun (Asr, Maghrib): without it the shadow at Asr reads
# about 1.0015 instead of 1.
PRAYER_CHECK = {"items": ("alt", "alt_geo", "az", "ha", "solar_time", "shadow", "shadow_beyond"),
                "events": ("sunrise", "noon", "sunset", "prayers"), "step_min": 0, "refraction": True}

# The ticks whose columns depend on the RA / Dec axes (of date or ICRF), and those that show an RA (hms or degrees):
# the RA / Dec and RA options matter only when one of them is chosen.
FRAME_ITEMS = {"daily": ("dec", "radec", "ecl"), "positions": ("ra", "dec", "ecl")}
RA_ITEMS = {"daily": ("radec",), "positions": ("ra",)}

# Positions table: the daily events that can add rows, (key, label, rows a day on average).
DAY_EVENTS = (("sunrise", "Sunrise", 1), ("noon", "Solar noon", 1), ("sunset", "Sunset", 1),
              ("civil", "Civil twilight", 2), ("nautical", "Nautical twilight", 2), ("astro", "Astronomical twilight", 2),
              ("prayers", "Prayer times", 6))
SUN_EVENTS = {"sunrise": (("sunrise", "Sunrise"),), "noon": (("noon", "Solar noon"),),
              "sunset": (("sunset", "Sunset"),),
              **{k: ((f"{k}_dawn", f"{n} dawn"), (f"{k}_dusk", f"{n} dusk"))
                 for k, n in (("civil", "Civil"), ("nautical", "Nautical"), ("astro", "Astronomical"))}}
PRAYER_ROWS = tuple(n for n in C.NAMES if n != "Sunrise")    # sunrise is an event of its own

SEASONS = ("March equinox", "June solstice", "September equinox", "December solstice")


@dataclass(frozen=True)
class Column:
    """One output column. `kind` says how the writers format the raw value:

    date (CivilDate), time ((seconds of the clock's day, day shift -1/0/+1 against the row's date)), datetime
    ((CivilDate, seconds of day)), dur (hours), sdur (signed hours, as [hh]:mm:ss), deg (degrees 0-360), sdeg (signed degrees), ra (hours), eot
    (seconds, signed), num (plain number with `dec` decimals), jd (Julian Date), text. `frame` names the centre of
    a column that can be topocentric or geocentric (see `framed`)."""
    key: str
    label: str
    kind: str
    dec: int = 4
    frame: str = ""                       # "topo" / "geo": shown in the heading of a column that can be either


@dataclass
class SunOptions:
    """What to export and how; filled from the user's choices. `items` are keys of `ITEMS[table]`."""
    table: str = "daily"
    items: tuple[str, ...] = PRESETS["daily"]["Basic"]
    step_min: int = 10                    # positions: minutes between grid rows; 0 = no grid (event rows only)
    up_only: bool = True                  # positions: only grid rows with the Sun's upper limb above the horizon
    alt_min: float | None = None          # positions: only grid rows with the shown altitude at least this (degrees)
    alt_max: float | None = None          # positions: ... and at most this (None: no limit)
    from_s: float = 0.0                   # positions: first grid row, seconds of the chosen clock's day
    to_s: float = DAY_SECONDS             # positions: last grid row at or before this (seconds of day)
    events: tuple[str, ...] = ()          # positions: also a row at each of these daily events (DAY_EVENTS keys)
    geocentric: bool = False              # RA / Dec, ecliptic and distance from the Earth's centre
    both: bool = False                    # ... from the place and from the Earth's centre, side by side
    j2000: bool = False                   # RA / Dec and ecliptic apparent on ICRF (J2000) axes, not of date
    refraction: bool = True               # altitudes as seen through the air; rise and set on the refracted horizon
    limb: bool = True                     # rise and set: upper limb (True) or centre of the disc on the horizon
    frame_both: bool = False              # RA / Dec and ecliptic on both axes, of date and ICRF, side by side
    limb_both: bool = False               # rise and set by the upper limb and by the centre, side by side
    clock: str = "local"                  # local | utc | tt
    seconds: bool = True
    dms: bool = False                     # angles as 12° 20′ 44″ instead of 12.3456°
    ra_hours: bool = True                 # RA as 18h 45m 12s (True) or in degrees
    jd: bool = False                      # add a Julian Date column
    delta_t: bool = False                 # add a ΔT column
    fmt: str = "xlsx"                     # xlsx | csv | txt
    header: bool = True                   # header block (place, settings, sources) above the table
    charts: bool = True                   # Excel, daily table: a Charts sheet


@dataclass
class Table:
    """A finished table: its columns, one dict per row, the header block lines (key, value) and a title."""
    kind: str
    title: str
    columns: list[Column]
    rows: list[dict]
    lines: list[tuple[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------------------- clocks
def tt_civil(tt: float) -> CivilDate:
    """TT Julian Date -> its TT calendar date and time (Julian calendar before 1582-10-15), to the millisecond."""
    y, mo, d, h, mi, s = ts.tt_jd(tt).tt_calendar()
    s = round(float(s), 3)
    if s >= 60.0:                                   # 59.9996 rounds to 60.000: carry into the next minute
        y, mo, d, h, mi, s = ts.tt_jd(tt + 0.0006 / 86400.0).tt_calendar()
        s = round(float(s), 3) if float(s) < 59.9995 else 0.0
    return CivilDate(int(y), int(mo), int(d), int(h), int(mi), s)


def clock_civil(tt: float, clock: str, offset_h: float) -> CivilDate:
    """A moment (TT Julian Date) on the chosen clock: local time (UTC or UT1 + the day's offset), UTC (UT1 outside
    the UTC era, see `timescale.utc_time`) or TT."""
    if clock == "tt":
        return tt_civil(tt)
    return to_civil(ts.tt_jd(tt), offset_h if clock == "local" else 0.0)


def clock_midnight(d: CivilDate, clock: str, offset_h: float) -> float:
    """TT Julian Date of 0h of date `d` on the chosen clock."""
    if clock == "tt":
        return float(ts.tt(d.year, d.month, d.day).tt)
    return float(utc_time(CivilDate(d.year, d.month, d.day), offset_h if clock == "local" else 0.0).tt)


def _ymd(c: CivilDate) -> tuple[int, int, int]:
    return c.year, c.month, c.day


def time_cell(tt: float | None, row: CivilDate, clock: str, offset_h: float):
    """The value of a time column: (seconds of the clock's day, day shift against the row's date), None when the
    event does not occur."""
    if tt is None:
        return None
    c = clock_civil(tt, clock, offset_h)
    a, b = _ymd(c), _ymd(row)
    return c.seconds_of_day, (a > b) - (a < b)


def dt_cell(tt: float, clock: str, offset_h: float) -> tuple[CivilDate, float]:
    """The value of a datetime column: (date, seconds of day) on the chosen clock."""
    c = clock_civil(tt, clock, offset_h)
    return CivilDate(c.year, c.month, c.day), c.seconds_of_day


def jd_value(tt: float, clock: str) -> float:
    """Julian Date of a moment on the chosen clock's scale: JD(TT) for TT, else the civil JD (UTC or UT1)."""
    return float(tt) if clock == "tt" else float(jd(ts.tt_jd(tt)))


# ---------------------------------------------------------------------------------------- columns
def frames(opts: SunOptions, sky: bool = False) -> list[tuple[str, str]]:
    """(row-key suffix, heading label) of each centre the switchable columns are given for: the place ("", "topo"),
    the Earth's centre ("_g", "geo"), or both in that order. With `sky` (columns that also depend on the RA / Dec
    axes: RA, Dec, ecliptic) and `frame_both`, each centre comes twice, of date ("") then ICRF ("_j"): the row keys
    are key + centre + axes ("dec_g_j") and the heading names both ("topo, of date")."""
    if opts.both:
        centres = [("", "topo"), ("_g", "geo")]
    else:
        centres = [("_g", "geo")] if opts.geocentric else [("", "topo")]
    if sky and opts.frame_both:
        return [(c + a, f"{lab}, {name}") for c, lab in centres for a, name in (("", "of date"), ("_j", "ICRF"))]
    return centres


def framed(cols: list[Column], opts: SunOptions, sky: bool = False) -> list[Column]:
    """The columns once per chosen centre (`frames`; `sky` for those that also depend on the RA / Dec axes): keys
    suffixed, the frame named in the heading."""
    return [Column(c.key + sfx, c.label, c.kind, c.dec, lab) for sfx, lab in frames(opts, sky) for c in cols]


def time_first(cols: list[Column]) -> list[Column]:
    """The columns with JD and ΔT (when there) moved right after the first date or date-and-time column, so a row's
    moment reads together: "Date and time, JD, ΔT, Event, ..."."""
    extra = [c for c in cols if c.key in ("jd", "dt")]
    rest = [c for c in cols if c.key not in ("jd", "dt")]
    i = next((k + 1 for k, c in enumerate(rest) if c.kind in ("date", "datetime")), len(rest))
    return rest[:i] + extra + rest[i:]


def columns(opts: SunOptions) -> list[Column]:
    """The columns of the table `opts` asks for, in table order: the date (or date and time), JD and ΔT when
    asked for, then the ticked items (see `time_first`)."""
    on = set(opts.items)
    alt_lab = "Altitude" if opts.refraction else "Airless altitude"
    out: list[Column] = []

    def rs(key: str, label: str, kind: str, dec: int = 4) -> list[Column]:
        """A rise-and-set column: one, or with `limb_both` the upper-limb column and the centre one ("_c")."""
        if not opts.limb_both:
            return [Column(key, label, kind, dec)]
        return [Column(key, label, kind, dec, "upper limb"), Column(key + "_c", label, kind, dec, "centre")]
    if opts.table == "daily":
        out.append(Column("date", "Date", "date"))
        spec = [("sunrise", rs("sunrise", "Sunrise", "time")),
                ("noon", [Column("noon", "Solar noon", "time")]),
                ("sunset", rs("sunset", "Sunset", "time")),
                ("day_len", rs("day_len", "Day length", "dur")),
                ("rise_set_az", rs("rise_az", "Rise azimuth", "deg", 2) + rs("set_az", "Set azimuth", "deg", 2))]
        for key, ang in TWILIGHT:
            name = {"civil": "Civil", "nautical": "Nautical", "astro": "Astronomical"}[key]
            spec.append((key, [Column(f"{key}_dawn", f"{name} dawn", "time"),
                               Column(f"{key}_dusk", f"{name} dusk", "time")]))
        spec += [("night_len", rs("night_len", "Night length", "dur")),
                 ("noon_alt", [Column("noon_alt", f"Noon {alt_lab.lower()}", "sdeg", 4)]),
                 ("shadow", [Column("shadow", "Noon shadow ratio", "num", 3)]),
                 ("dec", framed([Column("dec", "Declination at noon", "sdeg", 4)], opts, True)),
                 ("eot", [Column("eot", "Equation of time", "eot")]),
                 ("dist", framed([Column("dist", "Distance (AU)", "num", 6)], opts)),
                 ("diam", framed([Column("diam", "Diameter (′)", "num", 3)], opts)),
                 ("radec", framed([Column("ra0", "RA at 0h", "ra"), Column("dec0", "Dec at 0h", "sdeg", 4)], opts,
                                  True)),
                 ("ecl", framed([Column("lon0", "Ecliptic longitude at 0h", "deg", 4)], opts, True))]
        for key, cols in spec:
            if key in on:
                out += cols
        if opts.jd:
            out.append(Column("jd", "JD at 0h", "jd"))
        if opts.delta_t:
            out.append(Column("dt", "ΔT at 0h (s)", "num", 2))
    elif opts.table == "positions":
        out.append(Column("time", "Date and time", "datetime"))
        if opts.events:
            out.append(Column("event", "Event", "text"))
        spec = [("alt", [Column("alt", alt_lab, "sdeg", 4)]), ("az", [Column("az", "Azimuth", "deg", 4)]),
                # without refraction Altitude is already airless: no second, identical column
                ("alt_geo", [Column("alt_geo", "Airless altitude", "sdeg", 4)]
                 if opts.refraction or "alt" not in on else []),
                ("airmass", [Column("airmass", "Air mass", "num", 3)]),
                ("ra", framed([Column("ra", "Right ascension", "ra")], opts, True)),
                ("dec", framed([Column("dec", "Declination", "sdeg", 4)], opts, True)),
                ("ha", [Column("ha", "Hour angle (°)", "sdeg", 4)]),
                ("ecl", framed([Column("elon", "Ecliptic longitude", "deg", 4),
                                Column("elat", "Ecliptic latitude", "sdeg", 5)], opts, True)),
                ("dist", framed([Column("dist", "Distance (AU)", "num", 6)], opts)),
                ("solar_time", [Column("solar_time", "Apparent solar time", "time")]),
                ("eot", [Column("eot", "Equation of time", "eot")]),
                ("shadow", [Column("shadow", "Shadow ratio", "num", 3)]),
                ("shadow_beyond", [Column("shadow_beyond", "Shadow beyond noon", "num", 3)]),
                ("shadow_az", [Column("shadow_az", "Shadow direction", "deg", 2)]),
                ("gha", [Column("gha", "Greenwich hour angle", "deg", 4)]),
                ("subsolar", [Column("sub_lat", "Subsolar latitude", "sdeg", 4),
                              Column("sub_lon", "Subsolar longitude", "sdeg", 4)])]
        for key, cols in spec:
            if key in on:
                out += cols
        if opts.jd:
            out.append(Column("jd", "JD", "jd"))
        if opts.delta_t:
            out.append(Column("dt", "ΔT (s)", "num", 2))
    else:
        out += [Column("event", "Event", "text"), Column("time", "Date and time", "datetime"),
                Column("alt", f"Sun {alt_lab.lower()} here", "sdeg", 2), Column("az", "Sun azimuth here", "deg", 2),
                Column("detail", "Detail", "text")]
        if opts.jd:
            out.append(Column("jd", "JD", "jd"))
        if opts.delta_t:
            out.append(Column("dt", "ΔT (s)", "num", 2))
    return time_first(out)


def grid_seconds(opts: SunOptions) -> np.ndarray:
    """Seconds of the clock's day of the positions grid: every `step_min` minutes from `from_s` up to `to_s`
    (inclusive; 86400 means to the end of the day, exclusive). One sample at `from_s` for a step of a day; none
    for step 0 or an empty window."""
    if opts.step_min <= 0:
        return np.array([])
    a = max(0.0, opts.from_s)
    if opts.step_min >= 1440:
        return np.array([a]) if a < DAY_SECONDS else np.array([])
    b = DAY_SECONDS if opts.to_s >= DAY_SECONDS else opts.to_s + 0.5     # +0.5 s: To itself is included
    return np.arange(a, b, opts.step_min * 60.0)


EVENTS_PER_YEAR = {"seasons": 4, "apsides": 2, "zenith": 2, "sun_times": 4, "day_extremes": 2}   # most a year gives


def estimate_rows(opts: SunOptions, n_days: int) -> int:
    """Rows the table will have, roughly: daily, one a day; events, the ticked kinds' most per year (the extremes
    twice with both limbs) in proportion to the days; positions, about half the grid when only the Sun-up rows are
    kept, plus the event rows (without the rows `merge_same_instant` joins)."""
    if opts.table == "daily":
        return n_days
    if opts.table == "events":
        per_year = sum(n * (2 if opts.limb_both and k in ("sun_times", "day_extremes") else 1)
                       for k, n in EVENTS_PER_YEAR.items() if k in opts.items)
        return max(1, math.ceil(per_year * n_days / 365.25))
    grid = len(grid_seconds(opts))
    if opts.up_only and 1 <= opts.step_min < 1440:
        grid = (grid + 1) // 2
    per_day = {k: n for k, _l, n in DAY_EVENTS}
    both = 1 if opts.limb_both else 0                       # a second sunrise or sunset row, by the centre
    events = sum(per_day.get(k, 0) + (both if k in ("sunrise", "sunset") else 0) for k in opts.events)
    if "prayers" in opts.events:                            # Dhuhr is solar noon, Maghrib is sunset (the refracted
        events -= ("noon" in opts.events) + (                # upper limb): one row each, not two
            "sunset" in opts.events and opts.refraction and (opts.limb or opts.limb_both))
    return n_days * (grid + events)


# ---------------------------------------------------------------------------------------- shared helpers
def chunks(days: list[CivilDate], ephemeris, size: int):
    """Consecutive stretches of at most `size` days, each served by one ephemeris file; a stretch that crosses the
    end of a file is split into single days (each day then uses the file of its noon)."""
    for i in range(0, len(days), size):
        chunk = days[i:i + size]
        try:
            same = (ephemeris.coverage_for(utc_time(chunk[0], 0)).path
                    == ephemeris.coverage_for(utc_time(chunk[-1], 0)).path)
        except Exception:  # noqa: BLE001 - day by day, so the ephemeris error names the day
            same = False
        if same:
            yield chunk
        else:
            yield from ([d] for d in chunk)


def radec(app, opts: SunOptions) -> tuple[np.ndarray, np.ndarray]:
    """(RA in hours, Dec in degrees) of an apparent position: true equator and equinox of date, or on the ICRF
    (J2000) axes. The latter is still the apparent position (light time, aberration, deflection): Horizons' #45
    "inertial apparent", not #1 "astrometric"."""
    ra, dec, _ = app.radec(epoch="date") if not opts.j2000 else app.radec()
    return ra.hours, dec.degrees


def ecliptic(app, opts: SunOptions) -> tuple[np.ndarray, np.ndarray]:
    """(ecliptic longitude 0-360, latitude) in degrees: true ecliptic and equinox of date, or J2000."""
    lat, lon, _ = app.frame_latlon(ecliptic_J2000_frame if opts.j2000 else ecliptic_frame)
    return lon.degrees % 360.0, lat.degrees


def horizon(obs: Observer, opts: SunOptions) -> float:
    """Altitude of the Sun's centre (airless) at rise and set: the observer's horizon (refraction + dip + terrestrial
    refraction, or the dip alone without refraction); the semidiameter is subtracted per day for the upper limb."""
    return obs.horizon_deg if opts.refraction else -obs.dip_deg


def terrestrial_text(obs: Observer, opts) -> str:
    """", terrestrial refraction 0.xxx°" for the export windows' rise-and-set note, or "" when it is 0 (at sea level)
    or refraction is off (it is part of the refraction)."""
    return f", terrestrial refraction {obs.terrestrial_deg:.3f}°" if opts.refraction and obs.terrestrial_deg else ""


def airmass(alt_deg: np.ndarray) -> np.ndarray:
    """Relative air mass for an apparent altitude (Kasten & Young 1989); NaN with the Sun below the horizon."""
    h = np.asarray(alt_deg, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = 1.0 / (np.sin(np.radians(h)) + 0.50572 * np.power(h + 6.07995, -1.6364))
    return np.where(h > 0, x, np.nan)


def shadow_ratio(alt_deg: np.ndarray) -> np.ndarray:
    """Shadow length of a vertical stick in stick heights; NaN with the Sun below the horizon."""
    h = np.asarray(alt_deg, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(h > 0, 1.0 / np.tan(np.radians(h)), np.nan)


def altitude_ok(alt_deg: np.ndarray, opts: SunOptions) -> np.ndarray:
    """True where an altitude (degrees, as shown) is within the positions table's altitude range (`alt_min`,
    `alt_max`; None is no limit)."""
    ok = np.ones(np.shape(alt_deg), dtype=bool)
    if opts.alt_min is not None:
        ok &= alt_deg >= opts.alt_min
    if opts.alt_max is not None:
        ok &= alt_deg <= opts.alt_max
    return ok


def eot_seconds(gha_deg: np.ndarray, T) -> np.ndarray:
    """Equation of time in seconds (apparent minus mean solar time) from the Sun's Greenwich hour angle (degrees,
    geocentric, of date) at the array Time `T`: apparent solar time at Greenwich is GHA + 12 h, mean solar time is
    UT1."""
    ast_h = gha_deg / 15.0 + 12.0
    mst_h = (np.asarray(T.ut1, dtype=float) + 0.5) % 1.0 * 24.0      # Julian Days start at noon
    return ((ast_h - mst_h + 12.0) % 24.0 - 12.0) * 3600.0


def num_cell(x) -> float | None:
    """A float for a table cell; None for NaN (shown as "—")."""
    v = float(x)
    return None if math.isnan(v) else v


def first_in(arr: np.ndarray, a: float, b: float) -> float | None:
    """The first value of sorted `arr` in [a, b], or None."""
    i = np.searchsorted(arr, a, side="left")
    return float(arr[i]) if i < len(arr) and arr[i] <= b else None


def last_in(arr: np.ndarray, a: float, b: float) -> float | None:
    """The last value of sorted `arr` in [a, b], or None."""
    i = np.searchsorted(arr, b, side="right") - 1
    return float(arr[i]) if i >= 0 and arr[i] >= a else None


# ---------------------------------------------------------------------------------------- daily
def sun_rise_set(bodies, obs: Observer, opts, t0s: np.ndarray, t1s: np.ndarray, lo: float, hi: float,
                 nut) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sunrises, sunsets, rise-and-set altitude per day) between `lo` and `hi` (TT Julian Dates), for the
    consecutive local days [t0s[k], t1s[k]): the upper limb (or the centre, `opts.limb`) on the horizon
    (`horizon`), the semidiameter taken at the middle of each day (it changes by under 0.01″ within a day). The
    altitudes are of the airless centre, in degrees; `nut` is a `calc.hourly_nutation` covering [lo, hi]. The Moon
    export uses this for its sunsets too."""
    earth, sun, _ = bodies
    v = obs.vantage(earth)
    n = len(t0s)
    bounds = np.append(t0s, t1s[-1])                        # day k is [bounds[k], bounds[k+1])
    alt_fn = S.sun_alt_fn(bodies, obs)                      # airless
    mids = ts.tt_jd((t0s + t1s) / 2)
    nut(mids)
    sd_day = np.degrees(np.arcsin(S.SUN_RADIUS_KM / v.at(mids).observe(sun).apparent().distance().km))
    h_day = horizon(obs, opts) - (sd_day if opts.limb else np.zeros(n))     # one altitude per day, also for the centre

    def above(tt):
        """Height (degrees) of the Sun's limb (or centre) above the day's horizon at each TT; > 0 while up."""
        t = ts.tt_jd(tt)
        nut(t)
        k = np.clip(np.searchsorted(bounds, tt, side="right") - 1, 0, n - 1)
        return alt_fn(t) - h_day[k]
    # Bracketed between transits, not sampled: a sampled search misses days or nights shorter than its step
    f_tr = almanac.meridian_transits(S.bodies_eph(bodies), sun, obs.topos)
    tr_t, _tr_v = C.discrete(lo, hi, f_tr, f_tr.step_days)
    rises, sets = S.bracketed_crossings(above, np.concatenate(([lo], tr_t, [hi])))
    return rises, sets, h_day


def _daily_chunk(obs: Observer, opts: SunOptions, days: list[CivilDate], offs: list[float], bodies) -> list[dict]:
    """The daily rows of consecutive days, all computed (the writers show the ticked columns). Raw TT Julian Dates
    of the events are kept under "_tt_<event>" keys for the events table."""
    earth, sun, _ = bodies
    v = obs.vantage(earth)
    n = len(days)
    bnd = [day_bounds(d, off) for d, off in zip(days, offs)]
    t0s = np.array([float(a.tt) for a, _b in bnd])
    t1s = np.array([float(b.tt) for _a, b in bnd])
    lo, hi = t0s[0] - 0.75, t1s[-1] + 1.0                   # dawns before midnight, the night after the last day
    nut = C.hourly_nutation(lo, hi)
    alt_fn = S.sun_alt_fn(bodies, obs)                      # airless

    f_tr = almanac.meridian_transits(S.bodies_eph(bodies), sun, obs.topos)
    tr_t, tr_v = C.discrete(lo, hi, f_tr, f_tr.step_days)
    ups = tr_t[tr_v == 1]
    # rise and set by one limb, or by both: row-key suffix ("" upper limb or the chosen one, "_c" centre) -> search
    limbs = [("", opts.limb)] if not opts.limb_both else [("", True), ("_c", False)]
    rs = {sfx: sun_rise_set(bodies, obs, replace(opts, limb=limb), t0s, t1s, lo, hi, nut) for sfx, limb in limbs}

    tw = {}
    for key, ang in TWILIGHT:
        def above(t, thr=-ang):
            nut(t)
            return (alt_fn(t) > thr).astype(int)
        t_, v_ = C.discrete(lo, hi, above, SEARCH_STEP)
        tw[key] = (t_[v_ == 1], t_[v_ == 0])

    rows: list[dict] = []
    noon_tt = np.empty(n)
    for k in range(n):
        a, b = t0s[k], t1s[k]
        noon = first_in(ups, a, b)
        r = {"_tt_noon": noon}
        mid = noon if noon is not None else (a + b) / 2
        noon_tt[k] = mid
        for key, _ang in TWILIGHT:
            r[f"_tt_{key}_dawn"] = last_in(tw[key][0], a - 0.5, mid)
            r[f"_tt_{key}_dusk"] = first_in(tw[key][1], mid, b + 0.5)
        rows.append(r)
    for sfx, (rises, sets, _h) in rs.items():
        for k in range(n):
            a, b = t0s[k], t1s[k]
            rise = first_in(rises, a, b)
            # Each sunrise with the sunset that ends its daylight, even after midnight (+1d): near the polar circles
            # the Sun can set after midnight, and the day's own early-morning sunset belongs to the day before.
            if rise is not None:
                sset = first_in(sets, rise, rise + 1.0)
                early = last_in(sets, a, rise)
                if (early is not None and k and rows[k - 1][f"_tt_sunrise{sfx}"] is None
                        and rows[k - 1][f"_tt_sunset{sfx}"] is None):
                    rows[k - 1][f"_tt_sunset{sfx}"] = early    # the end of a midnight-Sun spell: shown on its last day
            else:
                sset = last_in(sets, a, b)
                if sset is not None and k and sset == rows[k - 1][f"_tt_sunset{sfx}"]:
                    sset = None                             # already shown (+1d) with the day before's sunrise
            rows[k][f"_tt_sunrise{sfx}"], rows[k][f"_tt_sunset{sfx}"] = rise, sset
        for r in rows:                                      # after the pairing, which may give a row its sunset late
            s_ = r[f"_tt_sunset{sfx}"]
            r[f"_tt_next_rise{sfx}"] = first_in(rises, s_, s_ + 1.5) if s_ is not None else None

    # the Sun at each noon, and at 0h of each row's date on the chosen clock
    T = ts.tt_jd(noon_tt)
    nut(T)
    app = v.at(T).observe(sun).apparent()
    alt_geo = app.altaz()[0].degrees
    alt = S.refract_deg(alt_geo, obs.temperature_c, obs.pressure_hpa) if opts.refraction else alt_geo
    gapp = earth.at(T).observe(sun).apparent()             # both centres: `columns` shows the chosen one(s)
    fo = replace(opts, j2000=False) if opts.frame_both else opts      # the plain keys; the "_j" ones are ICRF
    fj = replace(opts, j2000=True)
    dec, dec_g = radec(app, fo)[1], radec(gapp, fo)[1]
    dist, dist_g = app.distance().au, gapp.distance().au
    # equation of time = apparent - mean solar time: mean noon (UT1) at this longitude minus the transit (UT1)
    eot_days = ((0.5 - obs.lon / 360.0) - (T.ut1 + 0.5) % 1.0 + 0.5) % 1.0 - 0.5
    T0 = ts.tt_jd(np.array([clock_midnight(d, opts.clock, off) for d, off in zip(days, offs)]))
    nut(T0)
    app0, gapp0 = v.at(T0).observe(sun).apparent(), earth.at(T0).observe(sun).apparent()
    (ra0, dec0), (ra0_g, dec0_g) = radec(app0, fo), radec(gapp0, fo)
    lon0, lon0_g = ecliptic(app0, fo)[0], ecliptic(gapp0, fo)[0]
    if opts.frame_both:
        dec_j, dec_gj = radec(app, fj)[1], radec(gapp, fj)[1]
        (ra0_j, dec0_j), (ra0_gj, dec0_gj) = radec(app0, fj), radec(gapp0, fj)
        lon0_j, lon0_gj = ecliptic(app0, fj)[0], ecliptic(gapp0, fj)[0]
    az_ev = {}
    for sfx in rs:
        for key in ("sunrise", "sunset"):
            have = [k for k in range(n) if rows[k][f"_tt_{key}{sfx}"] is not None]
            if have:
                Te = ts.tt_jd(np.array([rows[k][f"_tt_{key}{sfx}"] for k in have]))
                nut(Te)
                azs = v.at(Te).observe(sun).apparent().altaz()[1].degrees
                az_ev.update({(key + sfx, k): float(azs[i]) for i, k in enumerate(have)})
    dts = np.asarray(T0.delta_t, dtype=float)               # at 0h, the moment of the JD column

    for k, (d, off) in enumerate(zip(days, offs)):
        r = rows[k]
        r["date"] = d
        for key in ("noon", *(f"{t}_{e}" for t, _a in TWILIGHT for e in ("dawn", "dusk"))):
            r[key] = time_cell(r[f"_tt_{key}"], d, opts.clock, off)
        for sfx, (_ri, _se, h_day) in rs.items():
            rise, sset, nxt = r[f"_tt_sunrise{sfx}"], r[f"_tt_sunset{sfx}"], r[f"_tt_next_rise{sfx}"]
            r["sunrise" + sfx] = time_cell(rise, d, opts.clock, off)
            r["sunset" + sfx] = time_cell(sset, d, opts.clock, off)
            if rise is not None and sset is not None and sset > rise:
                r["day_len" + sfx] = (sset - rise) * 24.0
            elif rise is None and sset is None:
                r["day_len" + sfx] = 24.0 if alt_geo[k] > h_day[k] else 0.0      # midnight Sun / polar night
            else:
                r["day_len" + sfx] = None
            r["night_len" + sfx] = (nxt - sset) * 24.0 if sset is not None and nxt is not None else None
            r["rise_az" + sfx], r["set_az" + sfx] = az_ev.get(("sunrise" + sfx, k)), az_ev.get(("sunset" + sfx, k))
        r["noon_alt"] = float(alt[k])
        r["shadow"] = num_cell(shadow_ratio(alt[k]))
        r["dec"], r["dec_g"] = float(dec[k]), float(dec_g[k])
        r["eot"] = float(eot_days[k]) * 86400.0
        r["dist"], r["dist_g"] = float(dist[k]), float(dist_g[k])
        for sfx, au in (("", dist[k]), ("_g", dist_g[k])):
            r["diam" + sfx] = 2.0 * float(np.degrees(np.arcsin(S.SUN_RADIUS_KM / (au * S.AU_KM)))) * 60.0
        r["ra0"], r["dec0"], r["lon0"] = float(ra0[k]), float(dec0[k]), float(lon0[k])
        r["ra0_g"], r["dec0_g"], r["lon0_g"] = float(ra0_g[k]), float(dec0_g[k]), float(lon0_g[k])
        if opts.frame_both:                                 # the same on the ICRF axes (suffix "_j")
            r["dec_j"], r["dec_g_j"] = float(dec_j[k]), float(dec_gj[k])
            r["ra0_j"], r["dec0_j"], r["lon0_j"] = float(ra0_j[k]), float(dec0_j[k]), float(lon0_j[k])
            r["ra0_g_j"], r["dec0_g_j"], r["lon0_g_j"] = float(ra0_gj[k]), float(dec0_gj[k]), float(lon0_gj[k])
        r["jd"] = jd_value(float(T0.tt[k]), opts.clock)
        r["dt"] = float(dts[k])
    return rows


def compute_daily(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
                  opts: SunOptions, progress=None, cancelled=None) -> list[dict]:
    """Daily rows from `start` to `end` inclusive (see `_daily_chunk`). Raises InterruptedError on cancel."""
    obs = setup.observer(site)
    days = list(C.iter_days(start, end))
    out: list[dict] = []
    for chunk in chunks(days, ephemeris, CHUNK_DAYS["daily"]):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        offs = [offset_for(CivilDate(d.year, d.month, d.day, 12))[0] for d in chunk]
        mid = CivilDate(chunk[len(chunk) // 2].year, chunk[len(chunk) // 2].month, chunk[len(chunk) // 2].day, 12)
        out += _daily_chunk(obs, opts, chunk, offs, ephemeris.bodies(utc_time(mid, offs[len(chunk) // 2])))
        if progress:
            progress(len(out), len(days))
    return out


# ---------------------------------------------------------------------------------------- positions
def grid_instants(days: list[CivilDate], opts: SunOptions,
                  offset_for) -> tuple[np.ndarray, list[tuple[CivilDate, float]]]:
    """The sample instants (TT Julian Dates) of the positions table and their labels (date, seconds of day) on the
    chosen clock. A local day whose offset changes (DST) is labelled sample by sample with the offset in force."""
    secs = grid_seconds(opts)
    tts, labels = [], []
    if not len(secs):
        return np.array([]), labels
    for d in days:
        if opts.clock == "local":
            off_a = offset_for(CivilDate(d.year, d.month, d.day, 0, 0, 0))[0]
            off_b = offset_for(CivilDate(d.year, d.month, d.day, 23, 59, 59))[0]
            if off_a != off_b:
                for s in secs:
                    h, rem = divmod(int(s), 3600)
                    c = CivilDate(d.year, d.month, d.day, h, rem // 60, rem % 60)
                    off = offset_for(c)[0]
                    tts.append(float(utc_time(c, off).tt))
                    labels.append((d, float(s)))
                continue
            t0 = clock_midnight(d, "local", off_a)
        else:
            t0 = clock_midnight(d, opts.clock, 0.0)
        tts += list(t0 + secs / 86400.0)
        labels += [(d, float(s)) for s in secs]
    return np.array(tts), labels


SAME_INSTANT_DAYS = 1.0 / 86400.0               # events closer than a second are one row
SAME_EVENT = (("Solar noon", ("Dhuhr", "Jummah")), ("Sunset", ("Maghrib",)),     # (Sun event, prayer, same rule)
              ("Sunset (upper limb)", ("Maghrib",)), ("Sunset (centre)", ("Maghrib",)))


def merge_same_instant(ev: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Time-ordered (TT Julian Date, name) events with a Sun event and the prayer that is the same moment joined into
    one row, "Solar noon / Dhuhr", "Sunset / Maghrib": under the standard settings Dhuhr is the Sun's transit and
    Maghrib is sunset, so two rows would only repeat each other. They stay apart when the times differ (Maghrib
    without refraction, say). Other events are untouched."""
    out: list[tuple[float, str]] = []
    for tt, name in ev:
        joined = False
        for k in range(len(out) - 1, -1, -1):
            t0, n0 = out[k]
            if tt - t0 > SAME_INSTANT_DAYS:
                break
            for sun, prayers in SAME_EVENT:                   # either may come first when they differ by a hair
                if n0 == sun and name in prayers:
                    out[k], joined = (t0, f"{n0} / {name}"), True
                elif name == sun and n0 in prayers:
                    out[k], joined = (t0, f"{name} / {n0}"), True
            if joined:
                break
        if not joined:
            out.append((tt, name))
    return out


def _day_events(site: C.Site, setup: C.Setup, obs: Observer, opts: SunOptions, days: list[CivilDate],
                ephemeris, offset_for) -> tuple[list[float], list[str], list[float]]:
    """The chosen daily events (`opts.events`) of consecutive local days: (TT Julian Dates, names, the UTC offset
    of each event's local day), in time order. An event that does not occur on a day (polar day or night) is
    left out."""
    offs = [offset_for(CivilDate(d.year, d.month, d.day, 12))[0] for d in days]
    starts = np.array([float(day_bounds(d, off)[0].tt) for d, off in zip(days, offs)])
    a, b = float(starts[0]), float(day_bounds(days[-1], offs[-1])[1].tt)
    on = set(opts.events)
    found: dict[tuple[float, str], None] = {}             # (tt, name) without duplicates
    mid = days[len(days) // 2]
    bodies = ephemeris.bodies(utc_time(CivilDate(mid.year, mid.month, mid.day, 12), offs[len(days) // 2]))
    if on & {"sunrise", "sunset"}:
        # every rise and set in the range, straight from the search: a date near the polar circles can have two
        # sunsets (just after midnight and before the next), which the daily rows show on two dates
        ends = np.array([float(day_bounds(d, off)[1].tt) for d, off in zip(days, offs)])
        nut = C.hourly_nutation(a, b)
        for tag, limb in ((" (upper limb)", True), (" (centre)", False)) if opts.limb_both else (("", opts.limb),):
            rises, sets, _h = sun_rise_set(bodies, obs, replace(opts, limb=limb), starts, ends, a, b, nut)
            for key, name, times in (("sunrise", "Sunrise", rises), ("sunset", "Sunset", sets)):
                if key in on:
                    found.update({(float(tt), name + tag): None for tt in times})
    if on & (set(SUN_EVENTS) - {"sunrise", "sunset"}):
        for r in _daily_chunk(obs, opts, days, offs, bodies):
            for key, evs in SUN_EVENTS.items():
                if key in on and key not in ("sunrise", "sunset"):
                    for ev, name in evs:
                        if r[f"_tt_{ev}"] is not None:
                            found[(r[f"_tt_{ev}"], name)] = None
    if "prayers" in on:
        # from the day before: its Maghrib and Isha can fall after midnight, on the first day here
        first = utc_time(CivilDate(days[0].year, days[0].month, days[0].day, 12), 0)
        before = to_civil(ts.tt_jd(first.tt - 1.0), 0)
        for day in C.compute(site, setup, CivilDate(before.year, before.month, before.day), days[-1], ephemeris, offset_for, imsak_min=None):
            for name in PRAYER_ROWS:
                e = day.events.get(name)
                if e is not None and e.t is not None:
                    found[(float(e.t.tt), shown_name(name, day.date))] = None
    ev = merge_same_instant(sorted((tt, name) for tt, name in found if a <= tt < b))
    tts = [tt for tt, _n in ev]
    day_off = [offs[max(0, int(np.searchsorted(starts, tt, side="right")) - 1)] for tt in tts]
    return tts, [n for _t, n in ev], day_off


def compute_positions(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
                      opts: SunOptions, progress=None, cancelled=None) -> list[dict]:
    """One row per grid sample (every `opts.step_min` minutes of the chosen clock from `from_s` to `to_s`; with
    `up_only`, only while the Sun's upper limb is above the horizon) and one per chosen daily event (always kept,
    the Sun up or not), in time order. Raises InterruptedError on cancel."""
    obs = setup.observer(site)
    days = list(C.iter_days(start, end))
    hz = horizon(obs, opts)
    out: list[dict] = []
    done = 0
    for chunk in chunks(days, ephemeris, CHUNK_DAYS["positions"]):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        g_tt, labels = grid_instants(chunk, opts, offset_for)
        e_tt, e_names, e_offs = (_day_events(site, setup, obs, opts, chunk, ephemeris, offset_for)
                                 if opts.events else ([], [], []))
        n_grid = len(g_tt)
        tt = np.concatenate([np.asarray(g_tt, dtype=float), np.asarray(e_tt, dtype=float)])
        done += len(chunk)
        if len(tt):
            out += _position_rows(obs, opts, ephemeris, tt, n_grid, labels, e_names, e_offs, hz)
        if progress:
            progress(done, len(days))
    return out


def _position_rows(obs: Observer, opts: SunOptions, ephemeris, tt: np.ndarray, n_grid: int, labels: list,
                   e_names: list[str], e_offs: list[float], hz: float) -> list[dict]:
    """The rows for the instants `tt` (TT Julian Dates): the first `n_grid` are grid samples labelled by `labels`,
    the rest events named by `e_names`. One vectorised Skyfield call for all of them; rows in time order."""
    bodies = ephemeris.bodies(ts.tt_jd(float(tt[len(tt) // 2])))
    earth, sun, _ = bodies
    T = ts.tt_jd(tt)
    C.hourly_nutation(float(tt.min()), float(tt.max()))(T)
    app = obs.vantage(earth).at(T).observe(sun).apparent()
    alt_g, az, dist_v = app.altaz()
    alt_g, az = alt_g.degrees, az.degrees
    alt_r = S.refract_deg(alt_g, obs.temperature_c, obs.pressure_hpa)
    alt = alt_r if opts.refraction else alt_g
    sd = np.degrees(np.arcsin(S.SUN_RADIUS_KM / dist_v.km))
    keep = np.ones(len(tt), dtype=bool)
    if opts.up_only and opts.step_min < 1440:              # the grid only: event rows are always kept
        keep[:n_grid] = (alt_g + sd > hz)[:n_grid]
    keep[:n_grid] &= altitude_ok(alt, opts)[:n_grid]
    on = set(opts.items)
    fo = replace(opts, j2000=False) if opts.frame_both else opts      # the plain keys; the "_j" ones are ICRF
    fj = replace(opts, j2000=True)
    ra, dec = radec(app, fo)
    elon, elat = ecliptic(app, fo)
    dist = app.distance().au
    nan = np.full(len(tt), np.nan)
    ra_g = dec_g = elon_g = elat_g = dist_g = gha = eot = sub_lat = sub_lon = nan
    ra_j = dec_j = elon_j = elat_j = ra_gj = dec_gj = elon_gj = elat_gj = nan
    if opts.frame_both:
        ra_j, dec_j = radec(app, fj)
        elon_j, elat_j = ecliptic(app, fj)
    if opts.geocentric or opts.both or on & {"gha", "eot", "subsolar"}:
        gapp = earth.at(T).observe(sun).apparent()
        ra_g, dec_g = radec(gapp, fo)
        elon_g, elat_g = ecliptic(gapp, fo)
        if opts.frame_both:
            ra_gj, dec_gj = radec(gapp, fj)
            elon_gj, elat_gj = ecliptic(gapp, fj)
        dist_g = gapp.distance().au
        gha = (T.gast - gapp.radec(epoch="date")[0].hours) * 15.0 % 360.0     # always of date, like sidereal time
        eot = eot_seconds(gha, T)
        sub = wgs84.subpoint_of(gapp)
        sub_lat, sub_lon = sub.latitude.degrees, sub.longitude.degrees
    ha = (app.hadec()[0].hours * 15.0 + 180.0) % 360.0 - 180.0
    am = airmass(alt_r)
    sh = shadow_ratio(alt)
    beyond = nan
    if "shadow_beyond" in on:
        # the day's noon shadow, from the topocentric declination of date at the nearest noon (as `prayer` takes it
        # for Asr), refracted like the shadow itself when altitudes are; the Sun's hour angle grows 360° in a solar
        # day, so noon was ha/360 days ago
        tn = tt - ha / 360.0
        Tn = ts.tt_jd(tn)
        C.hourly_nutation(float(tn.min()), float(tn.max()))(Tn)
        dec_n = obs.vantage(earth).at(Tn).observe(sun).apparent().radec(epoch="date")[1].degrees
        noon_alt = 90.0 - np.abs(obs.lat - dec_n)
        if opts.refraction:
            noon_alt = S.refract_deg(noon_alt, obs.temperature_c, obs.pressure_hpa)
        beyond = sh - shadow_ratio(noon_alt)
    dts = np.asarray(T.delta_t, dtype=float) if opts.delta_t else None
    rows = []
    for i in np.flatnonzero(keep):
        up = alt[i] > 0
        if i < n_grid:
            label, event = labels[i], ""
        else:
            j = i - n_grid
            label, event = dt_cell(float(tt[i]), opts.clock, e_offs[j]), e_names[j]
        r = {"time": label, "event": event, "_tt": float(tt[i]), "alt": float(alt[i]), "az": float(az[i]),
             "alt_geo": float(alt_g[i]), "airmass": num_cell(am[i]), "ra": float(ra[i]), "dec": float(dec[i]),
             "ha": float(ha[i]), "elon": float(elon[i]), "elat": float(elat[i]), "dist": float(dist[i]),
             "ra_g": num_cell(ra_g[i]), "dec_g": num_cell(dec_g[i]), "elon_g": num_cell(elon_g[i]),
             "elat_g": num_cell(elat_g[i]), "dist_g": num_cell(dist_g[i]),
             "ra_j": num_cell(ra_j[i]), "dec_j": num_cell(dec_j[i]), "elon_j": num_cell(elon_j[i]),
             "elat_j": num_cell(elat_j[i]), "ra_g_j": num_cell(ra_gj[i]), "dec_g_j": num_cell(dec_gj[i]),
             "elon_g_j": num_cell(elon_gj[i]), "elat_g_j": num_cell(elat_gj[i]),
             "solar_time": ((float(ha[i]) / 15.0 + 12.0) * 3600.0, 0),     # hour angle + 12 h, seconds of day
             "eot": num_cell(eot[i]), "gha": num_cell(gha[i]), "sub_lat": num_cell(sub_lat[i]),
             "sub_lon": num_cell(sub_lon[i]), "shadow": num_cell(sh[i]), "shadow_beyond": num_cell(beyond[i]),
             "shadow_az": (float(az[i]) + 180.0) % 360.0 if up else None}
        if opts.jd:
            r["jd"] = jd_value(float(tt[i]), opts.clock)
        if dts is not None:
            r["dt"] = float(dts[i])
        rows.append(r)
    rows.sort(key=lambda r: r["_tt"])                      # stable: a grid row before an event at the same instant
    return rows


# ---------------------------------------------------------------------------------------- events
def _passages(ephemeris, lat: float, lon: float, years: range, utc_offset_hours: float) -> list[tuple[float, float]]:
    """(TT Julian Date of the noon, its altitude) of every zenith passage at (lat, lon) in the given years."""
    obs = Observer(lat, lon)
    out = []
    for y in years:
        bodies = ephemeris.bodies(utc_time(CivilDate(y, 7, 1, 12), 0))
        sy = compute_year(bodies, obs, y, utc_offset_hours)
        out += [(float(sy.noons[i].tt), float(sy.noon_alt[i])) for i in sy.zenith]
    return out


def compute_events(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
                   opts: SunOptions, progress=None, cancelled=None) -> list[dict]:
    """The Sun's events from local midnight of `start` to local midnight after `end`, in time order, each with the
    Sun's altitude and azimuth at the place then. Raises InterruptedError on cancel."""
    obs = setup.observer(site)
    on = set(opts.items)
    off_a = offset_for(CivilDate(start.year, start.month, start.day, 12))[0]
    off_b = offset_for(CivilDate(end.year, end.month, end.day, 12))[0]
    a = float(day_bounds(start, off_a)[0].tt)
    b = float(day_bounds(end, off_b)[1].tt)
    years = range(start.year, end.year + 1)
    found: list[tuple[float, str, str]] = []          # (TT, event, detail)
    steps, step = 5, [0]

    def tick() -> None:
        """One of the `steps` stages finished: check for cancel, report progress."""
        step[0] += 1
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        if progress:
            progress(step[0], steps)

    bodies = ephemeris.bodies(ts.tt_jd((a + b) / 2))
    earth, sun, _ = bodies
    if "seasons" in on:
        t_, v_ = almanac.find_discrete(ts.tt_jd(a), ts.tt_jd(b), almanac.seasons(S.bodies_eph(bodies)))
        found += [(float(t), SEASONS[int(x)], f"Sun's apparent ecliptic longitude {90 * int(x)}°")
                  for t, x in zip(np.atleast_1d(t_.tt), np.atleast_1d(v_))]
    tick()
    if "apsides" in on:
        def dist(t):
            return earth.at(t).observe(sun).distance().au
        dist.step_days = 5.0
        for fn, name in ((find_minima, "Perihelion"), (find_maxima, "Aphelion")):
            t_, v_ = fn(ts.tt_jd(a - 10), ts.tt_jd(b + 10), dist)
            last = -1e9
            for t, x in zip(np.atleast_1d(t_.tt), np.atleast_1d(v_)):
                t = float(t)
                if t - last < 30.0:                       # the flat extremum can be found twice, seconds apart
                    continue
                last = t
                if a <= t < b:
                    found.append((t, name, f"Earth – Sun {float(x):.6f} AU"))
    tick()
    if "zenith" in on:
        for tt, alt in _passages(ephemeris, site.lat, site.lon, years, off_a):
            found.append((tt, "Zenith passage", f"Sun straight overhead at noon (altitude {alt:.3f}° here)"))
    tick()
    if on & {"sun_times", "day_extremes"}:
        # an extreme belongs to its whole calendar year: search from 1 January to 31 December, and the filter below
        # keeps those inside the range (a March export has no "longest day", rather than March's own)
        whole = (CivilDate(start.year, 1, 1), CivilDate(end.year, 12, 31))
        try:
            rows = compute_daily(site, setup, *whole, ephemeris, offset_for, opts)
        except InterruptedError:
            raise
        except Exception:  # noqa: BLE001 - the ephemeris may not cover the rest of the year: use the range alone
            rows = compute_daily(site, setup, start, end, ephemeris, offset_for, opts)
        found += _extremes(rows, on, opts)
    tick()
    found = sorted((f for f in found if a <= f[0] < b), key=lambda f: f[0])
    out: list[dict] = []
    if found:
        T = ts.tt_jd(np.array([f[0] for f in found]))
        bodies = ephemeris.bodies(T[len(found) // 2])
        app = obs.vantage(bodies[0]).at(T).observe(bodies[1]).apparent()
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


def _extremes(rows: list[dict], on: set, opts: SunOptions) -> list[tuple[float, str, str]]:
    """Earliest and latest sunrise and sunset (by the chosen clock), and the longest and shortest day, from the
    daily rows. Ties keep the first day."""
    out = []
    by_year: dict[int, list[dict]] = {}                    # extremes are per calendar year, not of the whole range
    for r in rows:
        by_year.setdefault(r["date"].year, []).append(r)
    for yr_rows in by_year.values():
        for sfx, tag in ((("", " (upper limb)"), ("_c", " (centre)")) if opts.limb_both else (("", ""),)):
            out += _year_extremes(yr_rows, on, sfx, tag)
    return out


def _year_extremes(rows: list[dict], on: set, sfx: str = "", tag: str = "") -> list[tuple[float, str, str]]:
    """The extremes of one calendar year's daily rows (see `_extremes`); `sfx` picks the rise-and-set keys of one
    limb ("" or "_c") and `tag` is added to the event names (" (centre)")."""
    out = []

    def pick(key: str, fn) -> dict | None:
        cand = [r for r in rows if r.get(key + sfx) is not None and r[key + sfx][1] == 0]
        return fn(cand, key=lambda r: r[key + sfx][0]) if cand else None
    if "sun_times" in on:
        for key, word in (("sunrise", "sunrise"), ("sunset", "sunset")):
            for fn, adj in ((min, "Earliest"), (max, "Latest")):
                r = pick(key, fn)
                if r is not None:
                    out.append((r[f"_tt_{key}{sfx}"], f"{adj} {word}{tag}",
                                f"{word.capitalize()} at {hms(r[key + sfx][0], True)}"))
    if "day_extremes" in on:
        cand = [r for r in rows if r.get("day_len" + sfx) is not None and r["_tt_noon"] is not None]
        for fn, name in ((max, "Longest day"), (min, "Shortest day")):
            if cand:
                r = fn(cand, key=lambda r: r["day_len" + sfx])
                out.append((r["_tt_noon"], name + tag,
                            f"Day length {duration(r['day_len' + sfx], True)} (at solar noon)"))
    return out


# ---------------------------------------------------------------------------------------- text helpers
def hms(sec: float, seconds: bool) -> str:
    """Seconds of day -> "06:20:41" or, rounded to the minute, "06:21"."""
    if not seconds:
        m = int(round(sec / 60.0)) % 1440
        return f"{m // 60:02d}:{m % 60:02d}"
    s = int(round(sec)) % 86400
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def duration(hours: float, seconds: bool) -> str:
    """Hours -> "11h 33m" or "11h 33m 12s"."""
    if seconds:
        s = int(round(hours * 3600))
        return f"{s // 3600}h {s % 3600 // 60:02d}m {s % 60:02d}s"
    m = int(round(hours * 60))
    return f"{m // 60}h {m % 60:02d}m"


def signed_hms(hours: float, seconds: bool) -> str:
    """Signed hours -> "05:18:00" or "-00:03:00" (hours may pass 24); "05:18" without seconds, rounded."""
    unit = 1 if seconds else 60
    n = int(round(abs(hours) * 3600 / unit)) * unit
    sign = "-" if hours < 0 and n else ""
    text = f"{sign}{n // 3600:02d}:{n % 3600 // 60:02d}"
    return text + f":{n % 60:02d}" if seconds else text


def positions_rows_text(opts: SunOptions) -> str:
    """The positions table's rows in words, for the header block: the grid and its window, then the events."""
    a, b = hms(opts.from_s, False), hms(min(opts.to_s, DAY_SECONDS - 60), False)
    if opts.step_min <= 0:
        grid = ""
    elif opts.step_min >= 1440:
        grid = f"every day at {a}"
    else:
        whole = opts.from_s <= 0 and opts.to_s >= DAY_SECONDS
        grid = f"every {opts.step_min} min" + ("" if whole else f" from {a} to {b}")
        if opts.up_only:
            grid += ", Sun above the horizon only"
    if grid and (opts.alt_min is not None or opts.alt_max is not None):
        grid += ", " + altitude_range_text(opts)
    names = [lab.lower() for k, lab, _n in DAY_EVENTS if k in opts.events]
    ev = ("at " + ", ".join(names)) if names else ""
    return "; ".join(p for p in (grid, ev) if p) or "none"


def altitude_range_text(opts: SunOptions) -> str:
    """The altitude range of the positions grid in words: "altitude 0° to 6°", "altitude at least -18°"."""
    lo, hi = opts.alt_min, opts.alt_max
    if lo is not None and hi is not None:
        return f"altitude {lo:g}° to {hi:g}°"
    return f"altitude at least {lo:g}°" if lo is not None else f"altitude at most {hi:g}°"


# ---------------------------------------------------------------------------------------- entry point
TITLES = {"daily": "Sun almanac", "positions": "Sun positions", "events": "Sun events"}


def header_lines(site: C.Site, setup: C.Setup, opts: SunOptions, start: CivilDate, end: CivilDate,
                 zone: str, eph_name: str, ts_source: str) -> list[tuple[str, str]]:
    """The header block: place, period, clock, the reference settings and the data sources."""
    obs = setup.observer(site)
    clock = {"local": f"Local time ({zone})", "utc": "UTC (UT1 outside 1972 – the Earth-rotation data)",
             "tt": "Terrestrial Time (TT)"}[opts.clock]
    centre = "Topocentric and geocentric" if opts.both else "Geocentric" if opts.geocentric else "Topocentric"
    air = f"refraction {setup.temperature_c:g} °C, {setup.pressure_hpa:g} hPa" if opts.refraction else "no refraction"
    ref = ([centre + " RA / Dec, ecliptic and distance",
            ("apparent, on both the true equator and equinox of date and the ICRF (J2000) axes" if opts.frame_both
             else "apparent on ICRF (J2000) axes" if opts.j2000 else "true equator and equinox of date"), air]
           if opts.table != "events" else [f"altitude with {air}" if opts.refraction else "airless altitude"])
    limb = ("both the upper limb and the centre" if opts.limb_both else "upper limb" if opts.limb else "centre")
    rise = (f"{limb} of the Sun at {horizon(obs, opts):.4f}° "
            f"(refraction {obs.refraction_deg if opts.refraction else 0:.4f}° + dip {obs.dip_deg:.4f}°"
            f" + terrestrial refraction {obs.terrestrial_deg if opts.refraction else 0:.4f}°)")
    lines = [("Place", f"{site.name}" + (f", {site.country}" if site.country else "")
              + f" · {site.lat:.6f}, {site.lon:.6f} · height {obs.height_m:g} m"),
             ("Period", f"{start.year:04d}-{start.month:02d}-{start.day:02d} to {end.year:04d}-{end.month:02d}-{end.day:02d}"),
             ("Times", clock + ("" if opts.seconds else ", rounded to the minute")),
             ("Reference", " · ".join(ref))]
    if opts.table != "events" or set(opts.items) & {"sun_times", "day_extremes"}:   # only where rise and set count
        lines.append(("Rise and set", rise))
    if opts.table == "daily":
        lines.append(("Twilight", "Sun centre 6° (civil), 12° (nautical), 18° (astronomical) below the horizon"))
    if opts.table == "positions":
        lines.append(("Rows", positions_rows_text(opts)))
        on = set(opts.items)
        if on & {"solar_time", "shadow_beyond"}:
            lines.append(("Here", "apparent solar time = the Sun's hour angle + 12 h (sundial time); shadow beyond "
                                  "noon = shadow ratio − the day's noon shadow ratio (1 at Asr I, 2 at Asr II)"))
        if on & {"gha", "eot", "subsolar"}:
            lines.append(("Geocentric", "Greenwich hour angle, equation of time and subsolar point: from the "
                                        "Earth's centre, equator of date"))
        if "prayers" in opts.events:
            lines.append(("Prayer times", f"Fajr {setup.fajr_angle:g}°, Isha {setup.isha_angle:g}° below the "
                                          "horizon; Asr by the refracted Sun; exact instants, not rounded"))
    lines.append(("Sources", f"JPL {eph_name or 'DE44x'} · ΔT: {ts_source}"))
    return lines


def compute(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
            opts: SunOptions, zone: str = "", ts_source: str = "", progress: Callable[[int, int], None] | None = None,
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

