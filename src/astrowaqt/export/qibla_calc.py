"""Qibla export: the Qibla times over a date range, the Sun's passages over the Kaaba and its antipode, and a bearing
sheet for many places.

Pure calculation, like `sun_calc`: no GUI and no file code. Each table comes back as a `sun_calc.Table` of
`sun_calc.Column`s and one dict per row (column key -> raw value), so the same writers write it
as Excel, CSV or fixed-width text. Values stay raw (seconds of day, degrees, km).

Altitudes and shadow lengths are as seen: the airless altitude plus refraction for the place's temperature and
pressure (`sun.refract_deg`), since a real shadow follows the refracted Sun. Refraction does not change the azimuth,
so the Qibla times themselves are the same either way.

Times are always the place's local clock (the zone offset of each local day, as in the other exports): a Qibla time
is used outdoors with a stick and a watch. The Kaaba table can add a UTC column, because a passage is one moment
for the whole Earth. The places table shows each place's Qibla time in that place's own zone.

The Qibla-time search runs over stretches of a month (`CHUNK_DAYS`) with interpolated nutation
(`calc.hourly_nutation`), about 4.5 s for a year of days; the Kaaba passages cost about 0.4 s a year.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from astrowaqt.core import deltat as D
from astrowaqt.core import sun as S
from astrowaqt.core.formatting import compass_point
from astrowaqt.core.geomag import declination
from astrowaqt.core.qibla import (KAABA_LAT, KAABA_LON, UNRELIABLE_SUN_ALT, SolarQibla, great_circle_bearing,
                                  kaaba_day, kaaba_moments, qibla, solar_qibla_times)
from astrowaqt.core.timescale import CivilDate, day_bounds, to_civil, ts, utc_time
from . import calc as C
from . import sun_calc as SC
from .sun_calc import Column, Table

TABLES = ("times", "kaaba", "places")
TITLES = {"times": "Qibla times", "kaaba": "Sun over the Kaaba", "places": "Qibla bearings"}
CHUNK_DAYS = 31                                 # days searched at once: progress every month, memory stays small
MAX_ROWS = SC.MAX_ROWS
MAX_PLACES = 2000                               # directory towns in the places table, as in the Eclipse export
MAX_KAABA_YEARS = 100                           # about 0.4 s a year
KM_PER_DEG = 6371.0 * math.pi / 180.0           # one degree of arc on the mean Earth sphere, about 111.2 km
DISTANCE = {"km": 1.0, "mi": 1 / 1.609344, "nmi": 1 / 1.852}

# The items of each table: per table, groups of (item key, label). The date and the time of a row (times,
# Kaaba) or the place's name (places) are always there.
ITEMS = {
    "times": [
        ("Qibla time", [("where", "Qibla is")]),
        ("Sun", [("sun_az", "Azimuth"), ("sun_alt", "Altitude"), ("turn", "Turn rate"), ("window", "±1° window")]),
        ("Shadow", [("shadow", "Length"), ("shadow_az", "Direction"), ("caution", "Caution")]),
        ("Magnetic", [("magnetic", "Magnetic bearing"), ("decl", "Declination")]),
    ],
    "kaaba": [
        ("Passage", [("over", "Over"), ("utc", "UTC time"), ("off_km", "Off zenith (km)"),
                     ("off_deg", "Off zenith (°)")]),
        ("Here", [("align", "Exact alignment"), ("gap", "Gap to alignment"), ("alt", "Altitude"),
                  ("shadows", "Shadows point")]),
    ],
    "places": [
        ("Place", [("country", "Country"), ("lat", "Latitude"), ("lon", "Longitude"), ("elev", "Height")]),
        ("Qibla", [("true", "True bearing"), ("sphere", "Great-circle bearing"), ("point", "Compass point"),
                   ("dist", "Distance"), ("from_kaaba", "Bearing from Kaaba")]),
        ("Magnetic", [("magnetic", "Magnetic bearing"), ("decl", "Declination")]),
        ("That day", [("qtime", "Qibla time"), ("where", "Qibla is")]),
    ],
}
PRESETS = {
    "times": {"Basic": ("where", "shadow", "caution"),
              "Standard": ("where", "sun_az", "sun_alt", "shadow", "caution")},
    "kaaba": {"Basic": ("over", "align", "shadows"),
              "Standard": ("over", "utc", "off_km", "align", "alt", "shadows")},
    "places": {"Basic": ("country", "true", "dist"),
               "Standard": ("country", "true", "point", "dist", "magnetic", "decl")},
}
for _t, _groups in ITEMS.items():
    PRESETS[_t]["All"] = tuple(k for _g, items in _groups for k, _l in items)

# What each item gives and its units.
_MAG = ("Magnetic bearing: the Qibla on a compass, the true bearing minus the magnetic declination (World Magnetic "
        "Model). Local iron, cars and phones can pull a compass by several degrees.")
_DECL = "Magnetic declination: how far a compass needle points east (+) or west (−) of true north, degrees."
ITEM_TIPS = {
    "times": {
        "where": "Opposite the shadow: the Sun stands in the Qibla direction. Where the shadow points: the Sun is "
                 "exactly opposite it.",
        "sun_az": "The Sun's azimuth then, degrees from true north: the Qibla bearing or its opposite.",
        "sun_alt": "The Sun's altitude as seen (with refraction), degrees.",
        "turn": "How fast the Sun's azimuth, and so the shadow, turns then: degrees per minute.",
        "window": "Minutes the Sun stays within 1° of the Qibla direction (2° ÷ the turn rate): how exact the watch "
                  "must be.",
        "shadow": "Length of the shadow of an upright stick, in stick heights or in metres, from the seen altitude.",
        "shadow_az": "Where the shadow points, degrees from true north.",
        "caution": "When the shadow is hard to use: Sun nearly overhead, a short fast-turning shadow, or a long faint "
                   "one (the rules of `caution_text`).",
        "magnetic": _MAG, "decl": _DECL},
    "kaaba": {
        "over": "Kaaba: the Sun is overhead at the Kaaba, every shadow points away from the Qibla. Antipode: overhead "
                "at the opposite point of the Earth, every shadow points toward it.",
        "utc": "The same moment in UTC: one instant for the whole Earth.",
        "off_km": "How far the Sun passes from straight overhead at the Kaaba (or the antipode), km on the ground.",
        "off_deg": "The same in degrees from the zenith.",
        "align": "When the Sun here stands exactly in the Qibla direction (or opposite), a few seconds to minutes "
                 "from the passage.",
        "gap": "Exact alignment here minus the passage, seconds.",
        "alt": "The Sun's altitude here at the passage, as seen (with refraction); below 0 it is night here.",
        "shadows": "Which way shadows point here at the passage."},
    "places": {
        "true": "The Qibla along the WGS-84 geodesic (Karney), degrees from true north: the accurate value.",
        "sphere": "The great-circle bearing on a spherical Earth, as most published tables and phone apps give it; "
                  "within about 0.2° of the true bearing.",
        "point": "The 16-point compass name of the true bearing.",
        "dist": "Distance to the Kaaba along the geodesic.",
        "from_kaaba": "The bearing from the Kaaba to the place, degrees from true north.",
        "magnetic": _MAG, "decl": _DECL,
        "qtime": "That day's Qibla time in the place's own time (the Sun in the Qibla direction preferred).",
        "where": "Whether that time is opposite the shadow or where the shadow points."},
}

KINDS = ("both", "toward", "shadow")            # times table: which Qibla times
OVERS = ("both", "kaaba", "antipode")           # Kaaba table: which passages
SORTS = ("name", "distance", "bearing")         # places table: row order

# words of the "Qibla is" cell, in terms of the shadow ("toward the Sun" made people look at it)
WHERE = {True: "opposite the shadow", False: "where the shadow points"}
NO_TIME = "no Qibla time"


@dataclass
class QiblaOptions:
    """What to export and how; filled from the user's choices. `items` are keys of `ITEMS[table]`.
    `seconds`, `dms`, `ra_hours`, `fmt`, `header` and `charts` are read by the shared writers."""
    table: str = "times"
    items: tuple[str, ...] = PRESETS["times"]["Standard"]
    kinds: str = "both"                   # times: both kinds, the Sun in the Qibla direction only, or the shadow only
    empty_days: bool = False              # times: a row of dashes for each day without a Qibla time
    over: str = "both"                    # kaaba: the passages over the Kaaba, over the antipode, or both
    daylight_only: bool = False           # kaaba: only the passages with the Sun up here
    sort: str = "name"                    # places: row order
    stick_m: float | None = None          # shadow length in metres for a stick this tall; None: in stick heights
    distance_unit: str = "km"             # places: km | mi | nmi
    seconds: bool = True
    dms: bool = False                     # angles as 12° 20′ 44″ instead of 12.3456°
    ra_hours: bool = True                 # no RA here; the shared writers read it
    fmt: str = "xlsx"                     # xlsx | csv | txt
    header: bool = True                   # header block (place, settings, sources) above the table
    charts: bool = True                   # Excel, times table: a Charts sheet


@dataclass(frozen=True)
class PlaceInput:
    """One place of the bearing sheet: its Site, its Setup (heights, air) and its `offset_for(local noon)`."""
    site: C.Site
    setup: C.Setup
    offset_for: Callable


# ---------------------------------------------------------------------------------------- columns
def shadow_label(opts: QiblaOptions) -> str:
    """The shadow column's heading: in stick heights, or in metres for the chosen stick."""
    return "Shadow (× height)" if opts.stick_m is None else f"Shadow of a {opts.stick_m:g} m stick (m)"


def columns(opts: QiblaOptions) -> list[Column]:
    """The columns of the table `opts` asks for, in table order: the fixed ones, then the ticked items."""
    on = set(opts.items)
    if opts.table == "times":
        out = [Column("date", "Date", "date"), Column("time", "Qibla time", "time")]
        spec = [("where", [Column("where", "Qibla is", "text")]),
                ("sun_az", [Column("sun_az", "Sun azimuth", "deg", 2)]),
                ("sun_alt", [Column("sun_alt", "Sun altitude", "sdeg", 2)]),
                ("turn", [Column("turn", "Turn rate (°/min)", "num", 2)]),
                ("window", [Column("window", "±1° window (min)", "num", 1)]),
                ("shadow", [Column("shadow", shadow_label(opts), "num", 2)]),
                ("shadow_az", [Column("shadow_az", "Shadow direction", "deg", 2)]),
                ("caution", [Column("caution", "Caution", "text")]),
                ("magnetic", [Column("magnetic", "Magnetic bearing", "deg", 2)]),
                ("decl", [Column("decl", "Declination", "sdeg", 2)])]
    elif opts.table == "kaaba":
        out = [Column("date", "Date", "date"), Column("overhead", "Sun overhead", "time")]
        spec = [("over", [Column("over", "Over", "text")]),
                ("utc", [Column("utc", "Sun overhead (UTC)", "time")]),
                ("off_km", [Column("off_km", "Off zenith (km)", "num", 1)]),
                ("off_deg", [Column("off_deg", "Off zenith (°)", "num", 4)]),
                ("align", [Column("align", "Exact alignment here", "time")]),
                ("gap", [Column("gap", "Alignment − passage (s)", "num", 0)]),
                ("alt", [Column("alt", "Sun altitude here", "sdeg", 2)]),
                ("shadows", [Column("shadows", "Shadows point", "text")])]
    else:
        unit = opts.distance_unit
        out = [Column("name", "Place", "text")]
        spec = [("country", [Column("country", "Country", "text")]),
                ("lat", [Column("lat", "Latitude", "sdeg", 4)]), ("lon", [Column("lon", "Longitude", "sdeg", 4)]),
                ("elev", [Column("elev", "Height (m)", "num", 0)]),
                ("true", [Column("true", "True bearing", "deg", 2)]),
                ("sphere", [Column("sphere", "Great-circle bearing", "deg", 2)]),
                ("point", [Column("point", "Compass point", "text")]),
                ("dist", [Column("dist", f"Distance ({unit})", "num", 1)]),
                ("from_kaaba", [Column("from_kaaba", "Bearing from Kaaba", "deg", 2)]),
                ("magnetic", [Column("magnetic", "Magnetic bearing", "deg", 2)]),
                ("decl", [Column("decl", "Declination", "sdeg", 2)]),
                ("qtime", [Column("qtime", "Qibla time", "time")]),
                ("where", [Column("where", "Qibla is", "text")])]
    for key, cols in spec:
        if key in on:
            out += cols
    return out


def estimate_rows(opts: QiblaOptions, n_days: int, n_places: int = 1) -> int:
    """Rows the table will have, at most: two Qibla times a day, four passages a year, one row a place."""
    if opts.table == "times":
        return n_days * (1 if opts.kinds != "both" else 2)
    if opts.table == "kaaba":
        return 4 * max(1, round(n_days / 365.25))
    return n_places


# ---------------------------------------------------------------------------------------- shared helpers
def caution_text(e: SolarQibla) -> str:
    """How far the shadow can be trusted at a Qibla time, in words ("" when it is easy to use); the rule of
    `SolarQibla.caution` and `UNRELIABLE_SUN_ALT`."""
    if e.alt > UNRELIABLE_SUN_ALT:
        return "unreliable: Sun nearly overhead"
    if e.caution == "high":
        return "short shadow: use the exact time"
    if e.caution == "low":
        return "long, faint shadow"
    return ""


def shadow_length(alt_deg: float, opts: QiblaOptions) -> float | None:
    """Shadow length of a vertical stick: in stick heights, or in metres for `opts.stick_m`; None at night."""
    if alt_deg <= 0:
        return None
    ratio = 1.0 / math.tan(math.radians(alt_deg))
    return ratio if opts.stick_m is None else ratio * opts.stick_m


def decimal_year(tt: float) -> float:
    """Decimal year of a TT Julian Date (the magnetic model is indexed by decimal year, as in `AppState`)."""
    t = ts.tt_jd(tt)
    y = t.utc.year
    return float(y) + (tt - ts.utc(int(y), 1, 1).tt) / 365.25


def _magnetic(wmm, obs, q_az: float, tt: float) -> tuple[float | None, float | None]:
    """(magnetic bearing of the Qibla, magnetic declination) at a moment, or (None, None) outside the model."""
    d = declination(wmm, obs.lat, obs.lon, obs.height_m, decimal_year(tt))
    return (None, None) if d is None else ((q_az - d) % 360.0, d)


def _day_index(starts: np.ndarray, tt: float) -> int:
    """Index of the local day (by its start, TT Julian Dates) that holds `tt`."""
    return max(0, min(len(starts) - 1, int(np.searchsorted(starts, tt, side="right")) - 1))


# ---------------------------------------------------------------------------------------- times
def _time_row(e: SolarQibla, d: CivilDate, off: float, obs, q_az: float, opts: QiblaOptions, wmm) -> dict:
    """One row of the times table for the Qibla time `e` on local day `d` (UTC offset `off`)."""
    mag, dec = _magnetic(wmm, obs, q_az, float(e.time.tt)) if wmm is not None else (None, None)
    alt = S.seen_altitude(e.alt, obs)                 # the shadow follows the refracted Sun
    return {"date": d, "time": SC.time_cell(float(e.time.tt), d, "local", off), "where": WHERE[e.toward],
            "sun_az": e.az, "sun_alt": alt, "turn": e.turn, "window": 2.0 / e.turn if e.turn > 0 else None,
            "shadow": shadow_length(alt, opts),
            "shadow_az": (e.az + 180.0) % 360.0, "caution": caution_text(e), "magnetic": mag, "decl": dec,
            "_tt": float(e.time.tt), "_toward": e.toward}


def compute_times(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
                  opts: QiblaOptions, wmm=None, progress=None, cancelled=None) -> list[dict]:
    """One row per Qibla time from `start` to `end` inclusive (local days), in time order; with `empty_days`, a
    row with the date alone for each day without one. Raises InterruptedError on cancel."""
    obs = setup.observer(site)
    q_az = qibla(site.lat, site.lon).azimuth
    days = list(C.iter_days(start, end))
    want = {"both": (True, False), "toward": (True,), "shadow": (False,)}[opts.kinds]
    out: list[dict] = []
    done = 0
    for chunk in SC.chunks(days, ephemeris, CHUNK_DAYS):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        offs = [offset_for(CivilDate(d.year, d.month, d.day, 12))[0] for d in chunk]
        bnd = [day_bounds(d, off) for d, off in zip(chunk, offs)]
        starts = np.array([float(a.tt) for a, _b in bnd])
        a, b = starts[0], float(bnd[-1][1].tt)
        bodies = ephemeris.bodies(ts.tt_jd((a + b) / 2))
        events = solar_qibla_times(bodies, obs, ts.tt_jd(a), ts.tt_jd(b), C.hourly_nutation(a, b))
        per_day: list[list[SolarQibla]] = [[] for _ in chunk]
        for e in events:
            if e.toward in want and a <= float(e.time.tt) < b:
                per_day[_day_index(starts, float(e.time.tt))].append(e)
        for k, d in enumerate(chunk):
            if not per_day[k] and opts.empty_days:
                out.append({"date": d, "where": NO_TIME})
            out += [_time_row(e, d, offs[k], obs, q_az, opts, wmm) for e in per_day[k]]
        done += len(chunk)
        if progress:
            progress(done, len(days))
    return out


# ---------------------------------------------------------------------------------------- Kaaba
def compute_kaaba(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
                  opts: QiblaOptions, progress=None, cancelled=None) -> list[dict]:
    """The Sun's passages over the Kaaba and its antipode on the local days from `start` to `end` (`KaabaDay`):
    the moment and, by day here, the exact alignment. Raises InterruptedError on cancel."""
    obs = setup.observer(site)
    a = float(day_bounds(start, offset_for(CivilDate(start.year, start.month, start.day, 12))[0])[0].tt)
    b = float(day_bounds(end, offset_for(CivilDate(end.year, end.month, end.day, 12))[0])[1].tt)
    years = range(start.year, end.year + 1)          # the passages are in Jan, May, Jul, Nov: never near New Year
    out: list[dict] = []
    for i, y in enumerate(years):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        bodies = ephemeris.bodies(utc_time(CivilDate(y, 7, 1, 12), 0))
        for t, over in kaaba_moments(bodies, y):
            if not a <= float(t.tt) < b or (opts.over == "kaaba" and not over) or (opts.over == "antipode" and over):
                continue
            kd = kaaba_day(bodies, obs, t, over)
            if opts.daylight_only and not kd.usable:
                continue
            u = to_civil(t, 0.0)
            off = offset_for(CivilDate(u.year, u.month, u.day, u.hour, u.minute, int(u.second)))[0]
            c = to_civil(t, off)
            d = CivilDate(c.year, c.month, c.day)
            tt = float(t.tt)
            out.append({
                "date": d, "overhead": SC.time_cell(tt, d, "local", off), "over": "Kaaba" if over else "antipode",
                "utc": SC.time_cell(tt, d, "utc", 0.0), "off_km": kd.zenith_off * KM_PER_DEG,
                "off_deg": kd.zenith_off,
                "align": SC.time_cell(float(kd.align.time.tt), d, "local", off) if kd.align else None,
                "gap": (float(kd.align.time.tt) - tt) * 86400.0 if kd.align else None,
                "alt": S.seen_altitude(kd.alt, obs),
                "shadows": (("away from the Qibla" if over else "toward the Qibla") if kd.usable
                            else "— (night here)"),
                "_tt": tt, "_usable": kd.usable})
        if progress:
            progress(i + 1, len(years))
    out.sort(key=lambda r: r["_tt"])
    return out


# ---------------------------------------------------------------------------------------- places
def compute_places(places: list[PlaceInput], day: CivilDate, ephemeris, opts: QiblaOptions, wmm=None,
                   progress=None, cancelled=None) -> list[dict]:
    """One row per place: the Qibla bearing and distance, the magnetic bearing on `day` and, when ticked, that
    day's Qibla time in the place's own zone (the Sun in the Qibla direction preferred).
    Sorted by `opts.sort`. Raises InterruptedError on cancel."""
    on = set(opts.items)
    k = DISTANCE[opts.distance_unit]
    out: list[dict] = []
    for i, p in enumerate(places):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        s, obs = p.site, p.setup.observer(p.site)
        q = qibla(s.lat, s.lon)
        off = p.offset_for(CivilDate(day.year, day.month, day.day, 12))[0]
        t0, t1 = day_bounds(day, off)
        mag, dec = _magnetic(wmm, obs, q.azimuth, (float(t0.tt) + float(t1.tt)) / 2)
        r = {"name": s.name, "country": s.country, "lat": s.lat, "lon": s.lon, "elev": obs.height_m,
             "true": q.azimuth, "sphere": great_circle_bearing(s.lat, s.lon), "point": compass_point(q.azimuth),
             "dist": q.distance_km * k,
             "from_kaaba": (q.back_azimuth + 180.0) % 360.0, "magnetic": mag, "decl": dec, "qtime": None,
             "where": None}
        if on & {"qtime", "where"}:
            events = solar_qibla_times(ephemeris.bodies(t0), obs, t0, t1)
            e = next((e for e in events if e.toward), events[0] if events else None)
            if e is None:
                r["where"] = NO_TIME
            else:
                r["qtime"] = SC.time_cell(float(e.time.tt), day, "local", off)
                r["where"] = WHERE[e.toward]
        out.append(r)
        if progress:
            progress(i + 1, len(places))
    key = {"name": lambda r: (r["name"].casefold(), r["country"].casefold()), "distance": lambda r: r["dist"],
           "bearing": lambda r: r["true"]}[opts.sort]
    return sorted(out, key=key)


# ---------------------------------------------------------------------------------------- entry point
def _fmt_day(d: CivilDate) -> str:
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"


def header_lines(site: C.Site, setup: C.Setup, opts: QiblaOptions, start: CivilDate, end: CivilDate, zone: str,
                 eph_name: str, ts_source: str, wmm=None, n_places: int = 0,
                 scope: str = "") -> list[tuple[str, str]]:
    """The header block: place (or places, `scope` naming their country), period, clock, the Qibla's reference and
    the data sources."""
    kaaba = f"WGS-84 geodesic (Karney) to the Kaaba, {KAABA_LAT:.6f}° N, {KAABA_LON:.6f}° E"
    mag = f"{wmm.name}" if wmm is not None else "no World Magnetic Model loaded"
    secs = "" if opts.seconds else ", rounded to the minute"
    if opts.table == "places":
        where = f" in {scope}" if scope else ""
        return [("Places", f"{n_places} place{'s' if n_places != 1 else ''}{where}"), ("Date", _fmt_day(start)),
                ("Times", "each place's local time" + secs), ("Qibla", kaaba), ("Magnetic", mag),
                ("Sources", f"JPL {eph_name or 'DE44x'} · ΔT: {ts_source}")]
    obs = setup.observer(site)
    q = qibla(site.lat, site.lon)
    lines = [("Place", f"{site.name}" + (f", {site.country}" if site.country else "")
              + f" · {site.lat:.6f}, {site.lon:.6f} · height {obs.height_m:g} m"),
             ("Period", f"{_fmt_day(start)} to {_fmt_day(end)}" if opts.table == "times"
              else f"{start.year} to {end.year}" if start.year != end.year else f"{start.year}"),
             ("Times", f"Local time ({zone})" + secs),
             ("Qibla", f"{q.azimuth:.4f}° from true north, {q.distance_km:,.2f} km · {kaaba} · great circle on a "
                       f"sphere {great_circle_bearing(site.lat, site.lon):.4f}°")]
    air = (f"as seen, refraction {setup.temperature_c:g} °C, {setup.pressure_hpa:g} hPa (the shadow follows the "
           "refracted Sun; the azimuth, so the time, is the same without it)")
    if opts.table == "times":
        kinds = {"both": "the Sun in the Qibla direction and exactly opposite it",
                 "toward": "the Sun in the Qibla direction only", "shadow": "the Sun opposite the Qibla only"}
        lines.append(("Qibla times", f"{kinds[opts.kinds]}, with the Sun's centre above the horizon (airless)"))
        lines.append(("Altitude, shadow", air))
        lines.append(("Magnetic", mag))
    else:
        lines.append(("Passages", "the local noon at the Kaaba (or its antipode) on the day the Sun passes nearest "
                                  "to straight overhead there; the exact alignment is when the Sun here stands "
                                  "exactly in the Qibla direction (or opposite)"))
        lines.append(("Altitude", air))
    lines.append(("Sources", f"JPL {eph_name or 'DE44x'} · ΔT: {ts_source}"))
    return lines


def compute(site: C.Site, setup: C.Setup, start: CivilDate, end: CivilDate, ephemeris, offset_for,
            opts: QiblaOptions, zone: str = "", ts_source: str = "", wmm=None, places: list[PlaceInput] | None = None,
            scope: str = "", progress: Callable[[int, int], None] | None = None,
            cancelled: Callable[[], bool] | None = None) -> Table:
    """The table `opts.table` for the local days from `start` to `end` inclusive (the places table: for the day
    `start`, over `places`, or the one `site` when None; `scope` names their country in the title and the header,
    "" for places of several countries). `offset_for(local noon)` -> (UTC offset in hours, kind),
    as for `calc.compute`. Raises InterruptedError on cancel and Skyfield / ephemeris errors when the dates are not
    covered."""
    if opts.table == "times":
        rows = compute_times(site, setup, start, end, ephemeris, offset_for, opts, wmm, progress, cancelled)
    elif opts.table == "kaaba":
        rows = compute_kaaba(site, setup, start, end, ephemeris, offset_for, opts, progress, cancelled)
    else:
        places = places if places is not None else [PlaceInput(site, setup, offset_for)]
        rows = compute_places(places, start, ephemeris, opts, wmm, progress, cancelled)
    try:
        eph = ephemeris.coverage_for(utc_time(start, 0)).path.name
    except Exception:  # noqa: BLE001 - informative only
        eph = ""
    if opts.table == "places":
        title = TITLES["places"] + (f" – {scope}" if scope else "") + f" – {_fmt_day(start)}"
    else:
        title = f"{TITLES[opts.table]} – {site.name}" + (f", {site.country}" if site.country else "")
    return Table(opts.table, title, columns(opts), rows,
                 header_lines(site, setup, opts, start, end, zone, eph, ts_source or D.data_origin(), wmm,
                              len(places) if places is not None else 0, scope))
