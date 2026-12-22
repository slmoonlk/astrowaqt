"""Crescent visibility on an evening after a new moon: Odeh's, Yallop's and the MABIMS criteria (GUI-free).

Odeh and Yallop look at the Moon and the Sun at the "best time", sunset + 4/9 of the lag (sunset to moonset). Yallop
uses the geocentric arc of vision ARCV (the Moon's altitude minus the Sun's, both seen from the Earth's centre and
projected on the observer's horizon) and the crescent width W from the geocentric elongation; Odeh the topocentric
ARCV and W. Each compares ARCV with a cubic in W: q = (ARCV − (11.8371 − 6.3226 W + 0.7319 W² − 0.1018 W³)) / 10
(Yallop, 1997) and V = ARCV − (7.1651 − 6.3226 W + ...) (Odeh, 2004), then reads a class from bands.

MABIMS (the 2021 limits of Brunei, Indonesia, Malaysia and Singapore) looks at sunset instead: the Moon's
topocentric, airless altitude and its geocentric elongation from the Sun must reach 3° and 6.4°. A criterion of limits
like it is a `LIMITS` entry and a `Criterion` with `limit_zones`. `CRITERIA` describes all three:
when each is judged, its zones and a rank (tier) for each zone.

`geometry` does it for an array of times in one vectorised call (the Moon export's crescent table uses it);
`evening` searches one evening's sunset and moonset at a place and returns the evening's times and
the Moon's numbers at them. An evening whose sunset comes before the new moon, or with the Moon setting
first, is "not visible" whatever the numbers say (as Odeh's maps have it). The same quantities
can be computed on a grid.
Angles are degrees, W arcminutes, times TT Julian Dates unless named Time."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from skyfield import almanac

from . import moon as M
from . import sun as S
from .observer import Observer
from .timescale import CivilDate, day_bounds, ts

YALLOP = ((0.216, "A", "easily visible"), (-0.014, "B", "visible under perfect conditions"),
          (-0.160, "C", "optical aid to find it, then naked eye"), (-0.232, "D", "will need optical aid"),
          (-0.293, "E", "not visible with a telescope"), (-math.inf, "F", "not visible, below the Danjon limit"))
# Odeh's B and C in plain words, the naked eye first (a reader who meets "optical aid" first takes it for aid only).
# His own (2004): B "visible by optical aid, and it could be seen by naked eye"; C "visible by optical aid only".
# Yallop's C, his own: "may need optical aid to find crescent before it can be seen with the naked eye".
ODEH = ((5.65, "A", "visible by naked eye"), (2.0, "B", "naked eye in a very clear sky; optical aid makes it sure"),
        (-0.96, "C", "not by naked eye; optical aid only"), (-math.inf, "D", "not visible even by optical aid"))
YALLOP_BASE = 11.8371                   # degrees: Yallop's ARCV at W = 0 (q = 0)
ODEH_BASE = 7.1651                      # degrees: Odeh's ARCV at W = 0 (V = 0)
BEST_SHARE = 4.0 / 9.0                  # the best time: this share of the lag after sunset (Yallop)
MABIMS_LIMITS = (3.0, 6.4)              # degrees: altitude and elongation at sunset (MABIMS, 2021)
LIMITS = {"mabims": MABIMS_LIMITS}      # the criteria judged by limits at sunset: key -> (altitude, elongation)
# The Danjon limit each criterion's author gives: the Moon's topocentric (apparent) elongation from the Sun below
# which no crescent shows, degrees. Odeh (2004) §7.3 and §8: 6.4°, the smallest elongation of a crescent seen with
# optical aid in his database (7.7° by naked eye); his zones are set by V alone, so it is a finding, not a rule.
# Yallop (1997) Table 5, note (E): "the apparent elongation of the Moon from the Sun is 7°, known as the Danjon
# limit", which with 1° of horizontal parallax he takes as geocentric ARCL 8° (q = −0.293, the edge of class F).
DANJON = {"odeh": 6.4, "yallop": 7.0}


@dataclass(frozen=True)
class Zone:
    """One class of a criterion: its code ("A"; empty for MABIMS), its words, and its rank
    (tier 1 the best, 5 the faintest; 0 not visible)."""
    code: str
    words: str
    tier: int


@dataclass(frozen=True)
class Criterion:
    """A visibility criterion: key, short name, full title (with its year), when it is
    judged ("best" time or "sunset"), its zones from the best down, a sentence giving its rule, and how many of the
    first zones are seen by the naked eye (`naked`) and with optical aid (`aided`, at least `naked`)."""
    key: str
    name: str
    title: str
    when: str
    zones: tuple[Zone, ...]
    rule: str
    naked: int
    aided: int


def _zones(bands, tiers) -> tuple[Zone, ...]:
    """Zones from a criterion's (lower bound, code, words) bands and their tiers."""
    return tuple(Zone(code, words[0].upper() + words[1:], t) for (_low, code, words), t in zip(bands, tiers))


# codes count the limits met (plain letters, so they print in any font)
def limit_zones(limits: tuple[float, float]) -> tuple[Zone, ...]:
    """A criterion of limits' four zones (MABIMS's), saying which limit holds the crescent back, with the limits in words: met,
    altitude only, elongation only, not met. No codes: the map writes no letters for them."""
    a, e = (f"{x:g}°" for x in limits)
    return (Zone("", f"Criterion met (altitude ≥ {a}, elongation ≥ {e})", 1),
            Zone("", f"Altitude met, elongation under {e}", 3),
            Zone("", f"Elongation met, altitude under {a}", 4),
            Zone("", "Criterion not met", 0))



CRITERIA = {
    "odeh": Criterion(
        "odeh", "Odeh", "Odeh (2004)", "best", _zones(ODEH, (1, 2, 3, 0)),
        "At the best time (sunset + 4/9 of the lag): V = ARCV − (7.1651 − 6.3226 W + 0.7319 W² − 0.1018 W³), with "
        "the topocentric arc of vision ARCV and crescent width W. A: V ≥ 5.65; B: V ≥ 2.00; C: V ≥ −0.96; D below.",
        2, 3),
    "yallop": Criterion(
        "yallop", "Yallop", "Yallop (1997)", "best", _zones(YALLOP, (1, 2, 3, 4, 5, 0)),
        "At the best time: q = (ARCV − (11.8371 − 6.3226 W + 0.7319 W² − 0.1018 W³)) / 10, with the geocentric "
        "ARCV and W from the geocentric elongation. A: q > 0.216; B: > −0.014; C: > −0.160; D: > −0.232; "
        "E: > −0.293; F below.", 2, 4),
    "mabims": Criterion(
        "mabims", "MABIMS", "MABIMS (2021)", "sunset", limit_zones(MABIMS_LIMITS),
        "At sunset: the Moon's altitude at least 3° (topocentric, airless) and its elongation from the Sun at least "
        "6.4° (geocentric). The limits of Brunei, Indonesia, Malaysia and Singapore since 2022.", 1, 1),
}


def yallop_class(q: float) -> tuple[str, str]:
    """(code A-F, words) of Yallop's q."""
    return next((code, words) for low, code, words in YALLOP if q > low)


def odeh_class(v: float) -> tuple[str, str]:
    """(code A-D, words) of Odeh's V."""
    return next((code, words) for low, code, words in ODEH if v >= low)


def limits_class(alt, elong, limits: tuple[float, float]):
    """A criterion of limits (MABIMS): the index into `limit_zones` of altitudes and elongations (degrees, at sunset; numbers or
    arrays): 0 both limits met, 1 the altitude only, 2 the elongation only, 3 neither."""
    a, e = np.asarray(alt) >= limits[0], np.asarray(elong) >= limits[1]
    return np.where(a & e, 0, np.where(a, 1, np.where(e, 2, 3)))


def width_term(w) -> np.ndarray:
    """The cubic in the crescent width W (arcminutes) shared by Yallop and Odeh, without its constant term:
    -6.3226 W + 0.7319 W² - 0.1018 W³ (degrees of arc of vision)."""
    w = np.asarray(w, dtype=float)
    return -6.3226 * w + 0.7319 * w ** 2 - 0.1018 * w ** 3


def yallop_arcv(w, q: float) -> np.ndarray:
    """The geocentric ARCV (degrees) at which Yallop's q equals `q`, for widths `w` (arcminutes): the class
    boundaries."""
    return YALLOP_BASE + width_term(w) + 10.0 * q


def arcv_bounds(key: str, w: float) -> tuple[float, ...]:
    """Odeh's or Yallop's zone limits turned into arcs of vision for one crescent width `w` (arcminutes): the ARCV
    (degrees) at each zone's lower bound, from the best zone down (the last is -inf). ARCV above the i-th value
    puts the crescent in zone i or better; Odeh's limits are on the topocentric ARCV and W, Yallop's on the
    geocentric ones. Raises KeyError for a criterion of limits (MABIMS)."""
    base, bands, k = {"odeh": (ODEH_BASE, ODEH, 1.0), "yallop": (YALLOP_BASE, YALLOP, 10.0)}[key]
    f = base + float(width_term(w))
    return tuple(f + k * low for low, _code, _words in bands)


def least_arcv(key: str, w: float) -> float:
    """The arc of vision (degrees) at which Odeh's V or Yallop's q is zero for crescent width `w` (arcminutes): the
    height above the Sun that the criterion's number is measured from."""
    return {"odeh": ODEH_BASE, "yallop": YALLOP_BASE}[key] + float(width_term(w))


def geocentric_alt(ra_h, dec_deg, gast_h, lat: float, lon: float) -> np.ndarray:
    """Airless altitude (degrees) of a body seen from the Earth's centre, projected on the observer's horizon, from
    its geocentric RA / Dec of date and the Greenwich apparent sidereal time (hours)."""
    h = np.radians((np.asarray(gast_h) - np.asarray(ra_h)) * 15.0 + lon)
    d, phi = np.radians(dec_deg), math.radians(lat)
    s = math.sin(phi) * np.sin(d) + math.cos(phi) * np.cos(d) * np.cos(h)
    # rounding takes s just past ±1 with the body at the zenith or nadir (lat == dec, h == 0): NaN without the clip
    return np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))


def semidiameter(dist_km) -> np.ndarray:
    """The Moon's apparent radius in degrees seen from `dist_km` (array or scalar)."""
    return np.degrees(np.arcsin(M.MOON_RADIUS_KM / np.asarray(dist_km, dtype=float)))


def geometry(bodies, obs: Observer, T) -> dict[str, np.ndarray]:
    """The Moon and Sun at the array Time `T` (best times) and Yallop's and Odeh's values: moon_alt, moon_az, sun_alt, sun_az
    (topocentric, airless), arcl (topocentric elongation), arcl_geo (geocentric elongation), arcv (topocentric),
    width (topocentric W, arcminutes), arcv_geo and width_geo (Yallop's), q (Yallop), v (Odeh), illum (percent), dist (the Moon's
    topocentric distance, km). One vectorised call each."""
    earth, sun, moon = bodies
    v = obs.vantage(earth)
    mt, st = v.at(T).observe(moon).apparent(), v.at(T).observe(sun).apparent()
    m_alt, m_az, m_dist = mt.altaz()
    s_alt, s_az, _ = st.altaz()
    m_alt, m_az, s_alt, s_az = m_alt.degrees, m_az.degrees, s_alt.degrees, s_az.degrees
    arcl_t = mt.separation_from(st).degrees
    sd_t = semidiameter(m_dist.km) * 60.0                # arcminutes
    w_topo = sd_t * (1.0 - np.cos(np.radians(arcl_t)))
    e = earth.at(T)
    mg, sg = e.observe(moon).apparent(), e.observe(sun).apparent()
    arcl_g = mg.separation_from(sg).degrees
    gast = T.gast
    mg_ra, mg_dec, _ = mg.radec(epoch="date")
    sg_ra, sg_dec, _ = sg.radec(epoch="date")
    arcv_g = (geocentric_alt(mg_ra.hours, mg_dec.degrees, gast, obs.lat, obs.lon)
              - geocentric_alt(sg_ra.hours, sg_dec.degrees, gast, obs.lat, obs.lon))
    w_yallop = sd_t * (1.0 - np.cos(np.radians(arcl_g)))
    arcv_t = m_alt - s_alt
    illum = np.asarray(almanac.fraction_illuminated(S.bodies_eph(bodies), "moon", T), dtype=float) * 100.0
    return {"moon_alt": m_alt, "moon_az": m_az, "sun_alt": s_alt, "sun_az": s_az, "arcl": arcl_t, "arcl_geo": arcl_g,
            "arcv": arcv_t,
            "width": w_topo, "arcv_geo": arcv_g, "width_geo": w_yallop,
            "q": (arcv_g - (YALLOP_BASE + width_term(w_yallop))) / 10.0,
            "v": arcv_t - (ODEH_BASE + width_term(w_topo)), "illum": illum, "dist": m_dist.km}


@dataclass
class Evening:
    """One evening's crescent at a place: sunset and moonset (Times; None when they do not occur near each other),
    the lag (hours), the Moon's age at sunset (hours after the new moon), the best time, the geometry there and at
    sunset (`geometry`'s scalars, `geo` and `at_sunset`) and the verdicts: (code, words) of Yallop and Odeh,
    `why_not` when the evening is not visible whatever the numbers say ("before the new moon": sunset before the
    conjunction; "the Moon sets first", "no moonset", "no sunset"); `zone` gives any criterion's class."""
    sunset: object | None
    moonset: object | None
    lag: float | None
    age: float | None
    best: object | None
    geo: dict
    yallop: tuple[str, str]
    odeh: tuple[str, str]
    why_not: str = ""
    at_sunset: dict | None = None

    @property
    def visible_words(self) -> str:
        return f"not visible: {self.why_not}" if self.why_not else f"{self.yallop[0]}: {self.yallop[1]}"

    def zone(self, key: str) -> int | None:
        """Index into CRITERIA[key].zones of this evening's class, or None when it is not visible whatever the
        numbers say (`why_not`)."""
        if self.why_not:
            return None
        if CRITERIA[key].when == "sunset":
            g = self.at_sunset or {}
            return int(limits_class(g["moon_alt"], g["arcl_geo"], LIMITS[key]))
        code = (self.odeh if key == "odeh" else self.yallop)[0]
        return next(i for i, z in enumerate(CRITERIA[key].zones) if z.code == code)


def evening(bodies, obs: Observer, day: CivilDate, offset: float, conj_tt: float) -> Evening:
    """The crescent on local date `day` (UTC `offset` hours) after the new moon at `conj_tt` (TT): the day's last
    sunset, the moonset nearest it within half a day, the best time and the geometry there and at sunset."""
    t0, t1 = day_bounds(CivilDate(day.year, day.month, day.day), offset)
    _rises, sets = S.rise_set(bodies, obs, t0, t1)
    if not sets:
        return Evening(None, None, None, None, None, {}, ("—", ""), ("—", ""), "no sunset")
    sset = sets[-1]
    _r, msets = M.rise_set(bodies, obs, ts.tt_jd(sset.tt - 0.5), ts.tt_jd(sset.tt + 0.5))
    mset = min(msets, key=lambda m: abs(m.tt - sset.tt)) if msets else None
    lag = (mset.tt - sset.tt) * 24.0 if mset is not None else None
    best_tt = sset.tt + BEST_SHARE * (mset.tt - sset.tt) if lag is not None and lag > 0 else sset.tt
    best = ts.tt_jd(best_tt)
    both = geometry(bodies, obs, ts.tt_jd(np.array([best_tt, sset.tt])))      # best time and sunset in one call
    g = {k: float(v[0]) for k, v in both.items()}
    at_sunset = {k: float(v[1]) for k, v in both.items()}
    why = ("before the new moon" if sset.tt < conj_tt else "no moonset" if lag is None else
           "the Moon sets first" if lag <= 0 else "")
    return Evening(sset, mset, lag, (sset.tt - conj_tt) * 24.0, best, g, yallop_class(g["q"]), odeh_class(g["v"]),
                   why, at_sunset)


def bright_limb(moon_alt: float, moon_az: float, sun_alt: float, sun_az: float) -> float:
    """The direction of the Moon's bright limb as the observer sees it: degrees counterclockwise from the direction
    of increasing azimuth (to the right when facing the Moon), 90 toward the zenith. The lit side faces the Sun
    along the great circle between them, so a crescent with the Sun straight below the Moon gives −90 (horns up).
    Altitudes and azimuths in degrees, topocentric; the Sun may be below the horizon."""
    def unit(h: float, a: float) -> np.ndarray:            # (north, east, up)
        h, a = math.radians(h), math.radians(a)
        return np.array([math.cos(h) * math.cos(a), math.cos(h) * math.sin(a), math.sin(h)])
    m, s = unit(moon_alt, moon_az), unit(sun_alt, sun_az)
    d = s - np.dot(s, m) * m                                # toward the Sun, in the sky's plane at the Moon
    up = np.array([0.0, 0.0, 1.0]) - m[2] * m               # toward the zenith, same plane
    right = np.array([-math.sin(math.radians(moon_az)), math.cos(math.radians(moon_az)), 0.0])   # increasing azimuth
    return math.degrees(math.atan2(np.dot(d, up), np.dot(d, right)))


def tilt(limb: float) -> float:
    """How far the bright limb (`bright_limb`, degrees) turns from straight down: 0 when the horns point straight up
    (the Sun right below the Moon), positive toward increasing azimuth, in (−180, 180]."""
    t = (limb + 90.0) % 360.0
    return t - 360.0 if t > 180.0 else t


def sky_track(bodies, obs: Observer, tt0: float, tt1: float, n: int = 33) -> dict[str, np.ndarray]:
    """The Moon's and the Sun's paths over the horizon from TT JD `tt0` to `tt1`, at n even steps: tt and
    moon_alt, moon_az, sun_alt, sun_az (degrees, topocentric, airless). One vectorised call."""
    earth, sun, moon = bodies
    v = obs.vantage(earth)
    tt = np.linspace(tt0, tt1, n)
    T = ts.tt_jd(tt)
    m_alt, m_az, _ = v.at(T).observe(moon).apparent().altaz()
    s_alt, s_az, _ = v.at(T).observe(sun).apparent().altaz()
    return {"tt": tt, "moon_alt": m_alt.degrees, "moon_az": m_az.degrees, "sun_alt": s_alt.degrees,
            "sun_az": s_az.degrees}


# The time to look (the "sky rule", decided 2026-12-19): from the Sun this far below the horizon until the Moon is down
# to this height. Observers' rules of thumb, on airless altitudes; the criterion's verdict stays the claim.
LOOK_SUN_DEG = -3.0
LOOK_MOON_DEG = 2.0


def _crossing(tt: np.ndarray, alt: np.ndarray, i: int, level: float) -> float:
    """TT JD where `alt` crosses `level` between samples i and i + 1 (linear)."""
    a0, a1 = float(alt[i]), float(alt[i + 1])
    f = 0.0 if a1 == a0 else (level - a0) / (a1 - a0)
    return float(tt[i] + (tt[i + 1] - tt[i]) * min(1.0, max(0.0, f)))


def look_window(bodies, obs: Observer, ev: Evening, step_s: float = 10.0,
                cap_min: float = 180.0) -> tuple[float, float] | None:
    """The time to look for the crescent on evening `ev`, by the sky rule: (start, end) as TT JDs, from the first
    moment after sunset the Sun is `LOOK_SUN_DEG` (-3°) or lower to the last moment the Moon is `LOOK_MOON_DEG` (2°)
    or higher. Airless altitudes from one `sky_track` call, from sunset to moonset (at most `cap_min` minutes after
    sunset, where the window may then end) every `step_s` seconds, each edge interpolated between the two samples
    round it. None when there is no crescent (no sunset, no moonset after sunset, `why_not`) or no window: the Moon
    is under 2° up by the time the Sun is 3° down. Rounding to the minute is the display's: the start up, the end
    down."""
    if ev.why_not or ev.sunset is None or ev.moonset is None or ev.lag is None or ev.lag <= 0:
        return None
    t0 = ev.sunset.tt
    t1 = min(ev.moonset.tt, t0 + cap_min / 1440.0)
    n = max(2, int(math.ceil((t1 - t0) * 86400.0 / step_s)) + 1)
    tr = sky_track(bodies, obs, t0, t1, n)
    tt, sun, moon = tr["tt"], tr["sun_alt"], tr["moon_alt"]
    dark = np.nonzero(sun <= LOOK_SUN_DEG)[0]
    up = np.nonzero(moon >= LOOK_MOON_DEG)[0]
    if not dark.size or not up.size:
        return None
    i, j = int(dark[0]), int(up[-1])
    start = float(tt[0]) if i == 0 else _crossing(tt, sun, i - 1, LOOK_SUN_DEG)
    end = float(tt[-1]) if j == n - 1 else _crossing(tt, moon, j, LOOK_MOON_DEG)
    return (start, end) if start < end else None


def evening_track(bodies, obs: Observer, ev: Evening) -> dict[str, np.ndarray] | None:
    """`sky_track` for an evening: from 45 minutes before sunset (the Sun's way down) to 10 minutes after the later of sunset and moonset
    (an hour after sunset without a moonset); None without a sunset."""
    if ev.sunset is None:
        return None
    t0 = ev.sunset.tt - 45.0 / 1440.0
    end = max(ev.sunset.tt, ev.moonset.tt) if ev.moonset is not None else ev.sunset.tt + 50.0 / 1440.0
    return sky_track(bodies, obs, t0, end + 10.0 / 1440.0)
