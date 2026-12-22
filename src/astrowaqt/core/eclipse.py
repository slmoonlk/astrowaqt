"""Solar and lunar eclipses: finding them, their contacts, magnitudes and Saros series, how they look from a place,
and their tracks over time (GUI-free).

Lunar eclipses come from Skyfield's `eclipselib.lunar_eclipses` (Explanatory Supplement 11.2.3, the Earth's shadow
enlarged by Danjon's 1 %); the contacts are found here with the same geometry, so a contact and the eclipse type
always agree.

Solar eclipses are found from the Moon's shadow axis: at each new moon the Sun and the Moon (apparent, geocentric) are
taken in the Earth-fixed frame (ITRS), and the axis through them is compared with the Earth. The ellipsoid is turned
into a sphere of the equatorial radius by stretching z by a / b, so "the axis hits the Earth" is a line-sphere test.
In that frame:

- Δ, the distance of the Earth's centre from the axis, is smallest at greatest eclipse (gamma = ±Δ / a, measured
  without the stretch, positive when the axis passes north of the centre);
- the penumbra and umbra cones (radii `pen` and `umb` at the foot of the perpendicular from the centre) give the
  global contacts: P1 / P4 when Δ = a + pen, U1 / U4 when Δ = a + |umb|;
- where the axis hits the surface the umbra's sign says total (> 0) or annular (< 0, the antumbra); a path with
  both is hybrid.

The Moon's radius follows the NASA convention: k = 0.2725076 Earth radii for the penumbra and the partial phases,
k = 0.272281 for the umbra and the central phases; the Sun's radius is 696,000 km (959.63″ at 1 au).

Times are TT Julian Dates (floats), angles degrees, distances km, unless a name says otherwise. All searches are
vectorised: each step evaluates one array `Time`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from skyfield import almanac, eclipselib
from skyfield.api import wgs84
from skyfield.constants import AU_KM, C_AUDAY, ERAD
from skyfield.framelib import itrs
from skyfield.nutationlib import iau2000b_radians
from skyfield.relativity import add_aberration

from astrowaqt.core.observer import Observer
from astrowaqt.core.timescale import ts

A_KM = 6378.137                         # WGS-84 equatorial radius
B_KM = 6356.752314                      # ... polar radius
STRETCH = A_KM / B_KM                   # z scale that turns the ellipsoid into a sphere of radius a
E2 = 1.0 - (B_KM / A_KM) ** 2           # first eccentricity squared
SUN_R_KM = 696_000.0                    # eclipse convention: 959.63″ at 1 au
MOON_PEN_KM = 0.2725076 * A_KM          # Moon radius for penumbral / partial contacts (NASA k1)
MOON_UMB_KM = 0.272281 * A_KM           # ... and for umbral / central contacts (NASA k2)
SYNODIC_DAYS = 29.530588853
SAROS_LUNATIONS, INEX_LUNATIONS = 223, 358

STEP_S = 60.0                           # solar contact grid; each root is then refined (`_refine`) to well under 1 s
NEAR_S = 5.0                            # ... and the grid at the point of greatest eclipse, for the central duration
REFINE_S = 5.0                          # half the bracket `_refine` evaluates around a root
SPAN_H = 4.5                            # half of the window searched for contacts (P1 to P4 never exceeds 7 h)

SOLAR_KEYS = ("P1", "U1", "MAX", "U4", "P4")
LUNAR_KEYS = ("P1", "U1", "U2", "MAX", "U3", "U4", "P4")
CONTACT_NAMES = {
    "solar": {"P1": "Partial eclipse begins", "U1": "Central eclipse begins", "MAX": "Greatest eclipse",
              "U4": "Central eclipse ends", "P4": "Partial eclipse ends"},
    "lunar": {"P1": "Penumbral eclipse begins", "U1": "Partial eclipse begins", "U2": "Total eclipse begins",
              "MAX": "Greatest eclipse", "U3": "Total eclipse ends", "U4": "Partial eclipse ends",
              "P4": "Penumbral eclipse ends"},
}
LOCAL_NAMES = {"C1": "Eclipse begins", "C2": "Totality begins", "MAX": "Maximum", "C3": "Totality ends",
               "C4": "Eclipse ends", "SEEN": "Deepest seen"}
CONTACT_TIPS = {
    "solar": {"P1": "The Moon's penumbra first touches the Earth: at one spot, at sunrise, the partial eclipse begins.",
              "U1": "The umbra (antumbra, for an annular eclipse) first touches the Earth: the total (annular) "
                    "phase begins at the path's western end, at sunrise.",
              "MAX": "The shadow's axis passes closest to the Earth's centre: the eclipse is deepest on the Earth "
                     "as a whole (not necessarily where you are).",
              "U4": "The umbra (antumbra) leaves the Earth: the total (annular) phase ends at the path's eastern "
                    "end, at sunset.",
              "P4": "The penumbra leaves the Earth: the last partial eclipse ends, at sunset."},
    "lunar": {"P1": "The Moon enters the Earth's faint outer shadow, the penumbra: hard to see at first.",
              "U1": "The Moon touches the dark umbra: the partial eclipse begins, a bite out of its edge.",
              "U2": "The Moon is wholly inside the umbra: totality begins (it often turns copper-red).",
              "MAX": "The Moon is closest to the centre of the Earth's shadow.",
              "U3": "The Moon's edge leaves the umbra: totality ends.",
              "U4": "The Moon leaves the umbra: the partial eclipse ends.",
              "P4": "The Moon leaves the penumbra: the eclipse is over."},
}
LOCAL_TIPS = {"C1": "The Moon first touches the Sun's edge, seen from here.",
              "C2": "Seen from here, the Sun is wholly covered (total) or the Moon wholly inside it (annular).",
              "MAX": "The deepest moment seen from here (below the horizon when a Deepest seen row follows).",
              "SEEN": "The deepest moment while the Sun is above the horizon here.",
              "C3": "The total (annular) phase ends here.",
              "C4": "The Moon leaves the Sun's edge: the eclipse ends here."}


def contact_tip(ecl: "Eclipse", key: str) -> str:
    """What contact `key` means, in a sentence (the non-central U1 / U4 as in `contact_name`)."""
    if ecl.kind == "solar" and key in ("U1", "U4") and not ecl.central:
        return (f"The {'antumbra' if ecl.type == 'annular' else 'umbra'} {'reaches' if key == 'U1' else 'leaves'} "
                "the Earth near its edge; the shadow's axis never meets the Earth, so there is no central path.")
    return CONTACT_TIPS[ecl.kind][key]


def contact_name(ecl: "Eclipse", key: str) -> str:
    """A contact's name in words. A solar eclipse whose axis misses the Earth (non-central total or annular) has
    U1 / U4 too, but nothing central: there they are when the umbra (antumbra) touches and leaves the Earth."""
    if ecl.kind == "solar" and key in ("U1", "U4") and not ecl.central:
        shadow = "antumbra" if ecl.type == "annular" else "umbra"
        return f"The {shadow} {'reaches' if key == 'U1' else 'leaves'} the Earth"
    return CONTACT_NAMES[ecl.kind][key]


TYPES = {"solar": ("total", "annular", "hybrid", "partial"), "lunar": ("total", "partial", "penumbral")}


@dataclass(frozen=True)
class Contact:
    """One contact of an eclipse: `key` (P1, U1, U2, MAX, U3, U4, P4) and its TT Julian Date."""
    key: str
    tt: float


@dataclass(eq=False)
class Eclipse:
    """One eclipse as seen from the whole Earth.

    `magnitude` is the umbral magnitude of a lunar eclipse, or a solar eclipse's magnitude at greatest eclipse (the
    ratio of the apparent diameters on the central line, else the fraction of the Sun's diameter covered).
    `duration_s` is the totality of a lunar eclipse (U2 to U3), or a central solar eclipse's totality / annularity at
    the point of greatest eclipse; None otherwise. `lat` / `lon` (degrees) and `sun_alt` are the point of greatest
    eclipse (solar only). `path` is the central line as (lat, lon) arrays, empty for a non-central eclipse.
    """
    kind: str                       # "solar" | "lunar"
    type: str                       # see TYPES
    tt: float                       # greatest eclipse, TT JD
    magnitude: float
    gamma: float
    saros: int
    contacts: tuple[Contact, ...]
    penumbral_magnitude: float | None = None
    duration_s: float | None = None
    lat: float | None = None
    lon: float | None = None
    sun_alt: float | None = None
    path: tuple[np.ndarray, np.ndarray] = field(default_factory=lambda: (np.empty(0), np.empty(0)))
    path_tt: np.ndarray = field(default_factory=lambda: np.empty(0))     # TT of each central-line point

    @property
    def central(self) -> bool:
        """True for a solar eclipse whose axis meets the Earth (it has a central path)."""
        return self.kind == "solar" and len(self.path[0]) > 0

    def contact(self, key: str) -> float | None:
        """TT of the contact `key`, or None when this eclipse has no such contact."""
        return next((c.tt for c in self.contacts if c.key == key), None)

    @property
    def start_tt(self) -> float:
        return self.contacts[0].tt

    @property
    def end_tt(self) -> float:
        return self.contacts[-1].tt


@dataclass(eq=False)
class Local:
    """An eclipse seen from one place.

    `status`: "full" (the whole eclipse is above the horizon), "part" (some of it) or "none". `note` says why in
    words. `alt` gives the altitude (degrees, of the Sun or the Moon, geometric, centre) at each global contact key.
    `az` is the azimuth (degrees from north through east) there. `contacts` (solar only) are the local C1, C2, MAX,
    C3, C4 as TT (C2 / C3 only inside the central path), with the Sun's altitude (`contact_alt`) and azimuth
    (`contact_az`) and the position angle of the contact point on the Sun's limb (`contact_pa`, degrees from the
    Sun's north point through east: NASA's P); `magnitude` and `obscuration` (fraction of the Sun's area hidden)
    are the local maximum's. `rise_tt` / `set_tt` are when the body rises or sets during the eclipse (None when it
    does not).
    """
    status: str
    note: str
    alt: dict[str, float]
    contacts: dict[str, float] = field(default_factory=dict)
    contact_alt: dict[str, float] = field(default_factory=dict)
    magnitude: float | None = None
    obscuration: float | None = None
    rise_tt: float | None = None
    set_tt: float | None = None
    az: dict[str, float] = field(default_factory=dict)
    contact_az: dict[str, float] = field(default_factory=dict)
    contact_pa: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------- helpers
def _roots(t: np.ndarray, g: np.ndarray) -> tuple[list[float], list[float]]:
    """Where g crosses zero on the grid t, by linear interpolation: (falling crossings, rising crossings)."""
    s = np.signbit(g)
    idx = np.flatnonzero(s[:-1] != s[1:])
    down, up = [], []
    for i in idx:
        x = t[i] - g[i] * (t[i + 1] - t[i]) / (g[i + 1] - g[i])
        (down if g[i] > 0 else up).append(float(x))
    return down, up


def _refine(g, roots: list[float]) -> list[float]:
    """Roots found on a grid made sharper: `g` (a function of a TT array) evaluated REFINE_S either side of each
    root in one call, and the straight line through those two values (the error falls with the square of the
    bracket, so a 60 s grid's few-second error becomes a few milliseconds)."""
    if not roots:
        return roots
    r = np.asarray(roots, dtype=float)
    h = REFINE_S / 86400.0
    v = g(np.concatenate([r - h, r + h]))
    a, b = v[:len(r)], v[len(r):]
    ok = b != a
    return [float(x) for x in np.where(ok, r - h - a * 2 * h / np.where(ok, b - a, 1.0), r)]


def _vertex_min(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The minimum of a sampled smooth curve: the parabola through the lowest sample and its neighbours."""
    i = int(np.argmin(y))
    i = min(max(i, 1), len(y) - 2)
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = y0 - 2 * y1 + y2
    h = t[i + 1] - t[i]
    u = 0.5 * (y0 - y2) / den if den > 0 else 0.0
    u = max(-1.0, min(1.0, u))
    return float(t[i] + u * h), float(y1 - 0.25 * (y0 - y2) * u)


def _grid(t0: float, t1: float, step_s: float) -> np.ndarray:
    """TT JDs from t0 to t1 (inclusive) every step_s seconds."""
    n = max(2, int(math.ceil((t1 - t0) * 86400.0 / step_s)) + 1)
    return np.linspace(t0, t1, n)


def tt_time(tt):
    """A Skyfield Time at TT JD(s) with the IAU 2000B nutation (77 terms, good to 1 mas) instead of IAU 2000A
    (1365 terms, 0.1 mas). 1 mas moves the Moon 2 m and its shadow on the Earth less: nothing an eclipse shows,
    while 2000A's series took over half the search time (every frame change to the Earth's frame and every
    topocentric position needs the nutation)."""
    t = ts.tt_jd(tt)
    t._nutation_angles_radians = iau2000b_radians(t)       # Skyfield caches this per Time; set it first
    return t


def saros(kind: str, tt: float) -> int:
    """Saros series number of an eclipse at TT `tt`, from its lunation count to a reference eclipse: the count is
    split into saros (223 lunations, same series) and inex (358 lunations, next series) steps, keeping the saros part
    smallest (a series lasts at most about 85 saros, so this is the true split for every date the ephemerides
    reach)."""
    ref_tt, ref_series = _SAROS_REF[kind]
    n = round((tt - ref_tt) / SYNODIC_DAYS)
    i0 = (n * pow(INEX_LUNATIONS, -1, SAROS_LUNATIONS)) % SAROS_LUNATIONS
    best = min((i0 + k * SAROS_LUNATIONS for k in (-2, -1, 0, 1)),
               key=lambda i: abs((n - INEX_LUNATIONS * i) // SAROS_LUNATIONS))
    return ref_series + best


# reference eclipses: total solar 2027-08-02 (Saros 136), total lunar 2026-03-03 (Saros 133)
_SAROS_REF = {"solar": (float(ts.tt(2027, 8, 2, 10, 7, 50).tt), 136),
              "lunar": (float(ts.tt(2026, 3, 3, 11, 34, 52).tt), 133)}


# ---------------------------------------------------------------------------------------------------- solar
@dataclass(eq=False)
class _Shadow:
    """The Moon's shadow axis at an array of instants (see the module docstring); km, stretched frame."""
    delta: np.ndarray       # distance of the Earth's centre from the axis
    pen: np.ndarray         # penumbra radius at the foot of the perpendicular
    umb: np.ndarray         # umbra radius there (< 0: antumbra)
    foot: np.ndarray        # (3, n) the foot point
    moon: np.ndarray        # (3, n) the Moon
    axis: np.ndarray        # (3, n) unit vector Sun -> Moon
    dist: np.ndarray        # Sun - Moon distance
    gamma: np.ndarray       # signed, unstretched, in equatorial radii


def _shadow(bodies, tt: np.ndarray) -> _Shadow:
    """The shadow axis at TT JDs `tt` (one array Time, one call per body)."""
    earth, sun, moon = bodies
    t = tt_time(tt)
    e = earth.at(t)
    s = e.observe(sun).apparent().frame_xyz(itrs).km
    m = e.observe(moon).apparent().frame_xyz(itrs).km
    v = m - s
    dist = np.linalg.norm(v, axis=0)
    # gamma without the stretch
    d0 = v / dist
    f0 = m - np.sum(m * d0, axis=0) * d0
    gamma = np.linalg.norm(f0, axis=0) / A_KM * np.sign(f0[2])
    sq, mq = s.copy(), m.copy()
    sq[2] *= STRETCH
    mq[2] *= STRETCH
    vq = mq - sq
    d = vq / np.linalg.norm(vq, axis=0)
    s0 = -np.sum(mq * d, axis=0)                      # distance from the Moon to the foot, along the axis
    foot = mq + s0 * d
    pen = MOON_PEN_KM + s0 * (SUN_R_KM + MOON_PEN_KM) / dist
    umb = MOON_UMB_KM - s0 * (SUN_R_KM - MOON_UMB_KM) / dist
    return _Shadow(np.linalg.norm(foot, axis=0), pen, umb, foot, mq, d, dist, gamma)


def _geodetic(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude (degrees) of points in the stretched frame that lie on the sphere of radius a (that
    is, on the ellipsoid once unstretched)."""
    x, y, z = p[0], p[1], p[2] / STRETCH
    lat = np.degrees(np.arctan2(z, (1.0 - E2) * np.hypot(x, y)))
    return lat, np.degrees(np.arctan2(y, x))


def _axis_hit(sh: _Shadow) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the axis meets the Earth: (hit mask, (3, n) stretched points, umbra radius there). Points where the
    axis misses are the nearest point of the Earth's limb instead (the sub-shadow point of a partial eclipse)."""
    hit = sh.delta < A_KM
    s0 = -np.sum(sh.moon * sh.axis, axis=0)
    u = s0 - np.sqrt(np.clip(A_KM ** 2 - sh.delta ** 2, 0.0, None))
    pts = np.where(hit, sh.moon + u * sh.axis, sh.foot / sh.delta * A_KM)
    umb_hit = MOON_UMB_KM - u * (SUN_R_KM - MOON_UMB_KM) / sh.dist
    return hit, pts, umb_hit


def _new_moons(kernel, t0: float, t1: float) -> np.ndarray:
    """TT JDs of the new moons between t0 and t1 (a day of margin either side)."""
    t, y = almanac.find_discrete(ts.tt_jd(t0 - 1), ts.tt_jd(t1 + 1), almanac.moon_phases(kernel))
    return np.atleast_1d(t.tt)[np.atleast_1d(y) == 0]


def _topo_sun_moon(bodies, topos, tt: np.ndarray):
    """Topocentric apparent Sun and Moon from `topos` at TT JDs: (separation, Sun radius, Moon radius for the
    penumbra, Moon radius for the umbra, Sun altitude), all in degrees; plus the Sun and Moon positions."""
    earth, sun, moon = bodies
    v = (earth + topos).at(tt_time(tt))
    ps, pm = v.observe(sun).apparent(), v.observe(moon).apparent()
    sep = ps.separation_from(pm).degrees
    ds, dm = ps.distance().km, pm.distance().km
    rs = np.degrees(np.arcsin(SUN_R_KM / ds))
    rmp = np.degrees(np.arcsin(MOON_PEN_KM / dm))
    rmu = np.degrees(np.arcsin(MOON_UMB_KM / dm))
    return sep, rs, rmp, rmu, ps, pm


def _solar(bodies, t_new: float) -> Eclipse | None:
    """The solar eclipse at the new moon `t_new` (TT JD), or None when the penumbra misses the Earth."""
    coarse = _grid(t_new - 0.3, t_new + 0.3, 600.0)
    sh = _shadow(bodies, coarse)
    i = int(np.argmin(sh.delta - sh.pen))
    if sh.delta[i] - sh.pen[i] > A_KM + 2000.0:       # margin: the 10-minute grid moves the shadow ~600 km
        return None
    fine = _grid(coarse[max(i - 2, 0)], coarse[min(i + 2, len(coarse) - 1)], 10.0)
    t_max, _ = _vertex_min(fine, _shadow(bodies, fine).delta)
    grid = _grid(t_max - SPAN_H / 24, t_max + SPAN_H / 24, STEP_S)
    sh = _shadow(bodies, grid)
    g_pen = sh.delta - (A_KM + sh.pen)
    if g_pen.min() >= 0:
        return None
    at = _shadow(bodies, np.array([t_max]))
    hit, pts, umb_hit = _axis_hit(sh)
    p1, p4 = _roots(grid, g_pen)

    def pen_fn(t):
        """Distance of the Earth's limb from the penumbra's edge (km; < 0: the penumbra is on the Earth)."""
        x = _shadow(bodies, t)
        return x.delta - (A_KM + x.pen)

    def umb_fn(t):
        """... and from the umbra's (or antumbra's) edge."""
        x = _shadow(bodies, t)
        return x.delta - (A_KM + np.abs(x.umb))
    p1, p4 = _refine(pen_fn, p1[:1]), _refine(pen_fn, p4[-1:])
    contacts = [Contact("P1", p1[0])]
    g_umb = sh.delta - (A_KM + np.abs(sh.umb))
    u1, u4 = _roots(grid, g_umb)
    u1, u4 = _refine(umb_fn, u1[:1]), _refine(umb_fn, u4[-1:])
    if u1 and u4:
        contacts.append(Contact("U1", u1[0]))
    contacts.append(Contact("MAX", t_max))
    if u1 and u4:
        contacts.append(Contact("U4", u4[0]))
    contacts.append(Contact("P4", p4[0]))

    if hit.any():
        signs = np.sign(umb_hit[hit])
        kind = "hybrid" if (signs > 0).any() and (signs < 0).any() else ("total" if signs[0] > 0 else "annular")
        lat, lon = _geodetic(pts[:, hit])
        path, path_tt = (lat, lon), grid[hit]
    else:
        path, path_tt = (np.empty(0), np.empty(0)), np.empty(0)
        kind = ("total" if at.umb[0] > 0 else "annular") if u1 else "partial"
    _, p_max, _ = _axis_hit(at)
    lat0, lon0 = (float(v[0]) for v in _geodetic(p_max))
    # magnitude, duration and Sun altitude at the point of greatest eclipse, from that point's own view
    topos = wgs84.latlon(lat0, lon0)
    near = np.union1d(_grid(t_max - 600 / 86400, t_max + 600 / 86400, NEAR_S), [t_max])   # t_max itself too
    sep, rs, rmp, rmu, ps, _ = _topo_sun_moon(bodies, topos, near)
    j = int(np.searchsorted(near, t_max))
    if hit.any():
        # central (NASA's convention): the ratio of the apparent diameters at the point of greatest eclipse
        central_here = sep[j] < abs(rs[j] - rmu[j])
        mag = rmu[j] / rs[j] if central_here else (rs[j] + rmp[j] - sep[j]) / (2 * rs[j])
    else:
        # the axis misses the Earth (a partial eclipse, or a non-central total / annular one): NASA's Besselian
        # magnitude, (L1 - m) / (L1 + L2), with L1 and L2 the penumbra's and umbra's radii on the fundamental plane
        # (L2 < 0 for a total eclipse there: our `umb` with the sign turned) and m the distance of the Earth's
        # nearest point (its limb) from the axis; no central duration is given for these
        central_here = False
        mag = (at.pen[0] - max(0.0, at.delta[0] - A_KM)) / (at.pen[0] - at.umb[0])
    duration = None
    if central_here:
        c2, c3 = _roots(near, sep - np.abs(rs - rmu))

        def central_fn(t):
            """Separation less the difference of the radii (< 0: the central phase at the greatest point)."""
            sp, a, _b, c, _p, _m = _topo_sun_moon(bodies, topos, t)
            return sp - np.abs(a - c)
        c2, c3 = _refine(central_fn, c2[:1]), _refine(central_fn, c3[-1:])
        if c2 and c3:
            duration = (c3[0] - c2[0]) * 86400.0
    sun_alt = float(ps[j].altaz()[0].degrees)
    tt_max = float(t_max)
    return Eclipse("solar", kind, tt_max, float(mag), float(at.gamma[0]), saros("solar", tt_max), tuple(contacts),
                   duration_s=duration, lat=lat0, lon=lon0, sun_alt=sun_alt, path=path, path_tt=path_tt)


# ---------------------------------------------------------------------------------------------------- lunar
def _lunar_raw(kernel, tt: np.ndarray):
    """Skyfield's lunar-eclipse geometry at TT JDs (see `eclipselib.lunar_eclipses`): the shadow centre direction
    (anti-Sun, aberrated) and the Moon direction from the Earth's centre as (3, n) unit vectors (ICRS), and the
    Moon's, penumbra's and umbra's angular radii in radians."""
    sdict = {(s.center, s.target): s.spk_segment for s in kernel.segments}
    t = ts.tt_jd(tt)
    jd, fr = t.whole, t.tdb_fraction
    b, velocity = sdict[0, 3].compute_and_differentiate(jd, fr)
    e = sdict[3, 399].compute(jd, fr)
    m = sdict[3, 301].compute(jd, fr)
    s = sdict[0, 10].compute(jd, fr)
    earth_to_sun = (s - b - e) / AU_KM
    earth_to_moon = m - e
    add_aberration(earth_to_sun, velocity / AU_KM, np.linalg.norm(earth_to_sun, axis=0) / C_AUDAY)
    sun_km = np.linalg.norm(earth_to_sun, axis=0) * AU_KM
    moon_km = np.linalg.norm(earth_to_moon, axis=0)
    pi_m, pi_s, s_s = ERAD / 1e3 / moon_km, ERAD / 1e3 / sun_km, 696340.0 / sun_km    # Skyfield's own constants
    pen = 1.01 * pi_m + pi_s + s_s                    # Danjon: the shadow enlarged by 1 %
    umb = 1.01 * pi_m + pi_s - s_s
    moon_r = np.arcsin(1737.1 / moon_km)
    shadow = -earth_to_sun / np.linalg.norm(earth_to_sun, axis=0)
    return shadow, earth_to_moon / moon_km, moon_r, pen, umb, moon_km


def _offsets(shadow: np.ndarray, moon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Moon's offset from the shadow centre on the tangent plane there: (east, north) in degrees."""
    z = np.array([0.0, 0.0, 1.0])[:, None]
    east = np.cross(z, shadow, axis=0)
    east /= np.linalg.norm(east, axis=0)
    north = np.cross(shadow, east, axis=0)
    along = np.sum(moon * shadow, axis=0)
    return (np.degrees(np.arctan2(np.sum(moon * east, axis=0), along)),
            np.degrees(np.arctan2(np.sum(moon * north, axis=0), along)))


def _lunar_contacts(kernel, t_max: float) -> list[Contact]:
    """P1 ... P4 of the lunar eclipse greatest at `t_max` (only those that occur)."""
    grid = _grid(t_max - SPAN_H / 24, t_max + SPAN_H / 24, STEP_S)
    sh, mo, mr, pen, umb, _km = _lunar_raw(kernel, grid)
    sep = np.arccos(np.clip(np.sum(sh * mo, axis=0), -1.0, 1.0))
    out = [Contact("MAX", t_max)]
    for g, keys in ((sep - (pen + mr), ("P1", "P4")), (sep - (umb + mr), ("U1", "U4")),
                    (sep - (umb - mr), ("U2", "U3"))):
        down, up = _roots(grid, g)
        if down and up:
            out += [Contact(keys[0], down[0]), Contact(keys[1], up[-1])]
    order = {k: i for i, k in enumerate(LUNAR_KEYS)}
    return sorted(out, key=lambda c: order[c.key])


def _lunar(kernel, t0: float, t1: float) -> list[Eclipse]:
    """The lunar eclipses greatest between t0 and t1.

    Skyfield's `lunar_eclipses` only finds them: it searches with the Sun's apparent (aberrated) direction but
    computes its magnitudes from the geometric one, which moves the shadow by about 20" and the umbral magnitude by
    up to 0.01 (the total eclipse of 2015-04-04, umbral magnitude 1.0008 for NASA, came out 0.9995 and "partial"
    while its own totality lasted 4 minutes). So the greatest moment (the least distance from the shadow's centre),
    the magnitudes, gamma and the type are worked out here with the same apparent geometry as the contacts."""
    t, _codes, _det = eclipselib.lunar_eclipses(ts.tt_jd(t0 - 0.2), ts.tt_jd(t1 + 0.2), kernel)
    out = []
    for tt0 in np.atleast_1d(t.tt):
        near = _grid(float(tt0) - 0.05, float(tt0) + 0.05, 30.0)        # +-72 minutes holds the minimum
        sh, mo, _r, _p, _u, _km = _lunar_raw(kernel, near)
        sep = np.arccos(np.clip(np.sum(sh * mo, axis=0), -1.0, 1.0))
        tt, _ = _vertex_min(near, sep)
        if not t0 <= tt < t1:
            continue
        sh, mo, mr, pen, umb, km = _lunar_raw(kernel, np.array([tt]))
        d = float(np.arccos(np.clip(np.sum(sh * mo), -1.0, 1.0)))
        mr, pen, umb = float(mr[0]), float(pen[0]), float(umb[0])
        umag = (umb + mr - d) / (2 * mr)
        pmag = (pen + mr - d) / (2 * mr)
        if pmag <= 0:                                    # Skyfield's geometry counted a near miss
            continue
        contacts = _lunar_contacts(kernel, tt)
        c = {x.key: x.tt for x in contacts}
        kind = "total" if umag >= 1 else "partial" if umag > 0 else "penumbral"
        dur = (c["U3"] - c["U2"]) * 86400.0 if "U2" in c else None
        # gamma: the Moon's least distance from the shadow axis in equatorial Earth radii, positive north
        gamma = math.copysign(d * float(km[0]) / A_KM, float(_offsets(sh, mo)[1][0]))
        out.append(Eclipse("lunar", kind, tt, umag, gamma, saros("lunar", tt), tuple(contacts),
                           penumbral_magnitude=pmag, duration_s=dur))
    return out


# ---------------------------------------------------------------------------------------------------- search
def eclipses_between(ephemeris, t0: float, t1: float) -> list[Eclipse]:
    """Every solar and lunar eclipse greatest between TT JDs t0 and t1, in time order. `ephemeris` is the
    EphemerisManager; raises its EphemerisError when the span is not covered."""
    mid = ts.tt_jd((t0 + t1) / 2)
    kernel = ephemeris.kernel_for(mid)
    bodies = ephemeris.bodies(mid)
    found = _lunar(kernel, t0, t1)
    for tn in _new_moons(kernel, t0, t1):
        e = _solar(bodies, float(tn))
        if e is not None and t0 <= e.tt < t1:
            found.append(e)
    return sorted(found, key=lambda e: e.tt)


# ---------------------------------------------------------------------------------------------------- local view
def _obscuration(sep: float, rs: float, rm: float) -> float:
    """Fraction of the Sun's disc area covered by the Moon's (two circles: radii rs, rm, centres sep apart)."""
    if sep >= rs + rm:
        return 0.0
    if sep <= abs(rs - rm):
        return min(1.0, (rm / rs) ** 2)
    a = rs * rs * math.acos((sep * sep + rs * rs - rm * rm) / (2 * sep * rs))
    b = rm * rm * math.acos((sep * sep + rm * rm - rs * rs) / (2 * sep * rm))
    c = 0.5 * math.sqrt((-sep + rs + rm) * (sep + rs - rm) * (sep - rs + rm) * (sep + rs + rm))
    return (a + b - c) / (math.pi * rs * rs)


def _up_status(grid: np.ndarray, alt: np.ndarray, on: np.ndarray, horizon: float, body: str):
    """Visibility of the eclipse's `on` samples: (status, note, rise TT, set TT)."""
    up = alt > horizon
    rises, sets = _roots(grid, horizon - alt)       # falling: alt rises through the horizon
    rise = next((r for r in rises if on[np.searchsorted(grid, r).clip(0, len(on) - 1)]), None)
    set_ = next((s for s in sets if on[np.searchsorted(grid, s).clip(0, len(on) - 1) - 1]), None)
    seen = up & on
    if not on.any() or not seen.any():
        return "none", f"The {body} is below the horizon", None, None
    if seen.sum() == on.sum():
        return "full", "The whole eclipse is above the horizon", None, None
    if rise is not None and set_ is None:
        return "part", f"The {body} rises eclipsed", rise, None
    if set_ is not None and rise is None:
        return "part", f"The {body} sets during the eclipse", None, set_
    return "part", f"Part of the eclipse is above the horizon", rise, set_


def local(bodies, obs: Observer, ecl: Eclipse) -> Local:
    """How eclipse `ecl` looks from the observer: visibility, the altitude at each contact, and for a solar eclipse
    the local contacts, magnitude and obscuration. Altitudes are geometric (centre), compared with the observer's
    horizon (refraction and dip)."""
    earth, sun, moon = bodies
    grid = _grid(ecl.start_tt, ecl.end_tt, 30.0)
    keys = [c.key for c in ecl.contacts]
    tts = np.array([c.tt for c in ecl.contacts])
    if ecl.kind == "lunar":
        aa = obs.vantage(earth).at(tt_time(np.concatenate([grid, tts]))).observe(moon).apparent().altaz()
        alt_all = aa[0].degrees
        alt, at_contacts = alt_all[:len(grid)], alt_all[len(grid):]
        az = dict(zip(keys, map(float, aa[1].degrees[len(grid):])))
        # what counts is the umbral phase (U1 to U4) when there is one: the penumbral phase alone hardly shows,
        # and the "Where it's seen" list counts the same way
        a, b = ecl.contact("U1") or ecl.start_tt, ecl.contact("U4") or ecl.end_tt
        on = (grid >= a - 1e-9) & (grid <= b + 1e-9)
        status, note, rise, set_ = _up_status(grid, alt, on, obs.horizon_deg, "Moon")
        if status != "none" and ecl.type != "penumbral":
            note = note.replace("The whole eclipse", "The whole umbral eclipse")
        if status != "none" and ecl.type == "penumbral" and (ecl.penumbral_magnitude or 0) < 0.6:
            note += "; a penumbral eclipse this shallow is hard to notice"
        return Local(status, note, dict(zip(keys, map(float, at_contacts))), rise_tt=rise, set_tt=set_, az=az)
    sep, rs, rmp, rmu, ps, _ = _topo_sun_moon(bodies, obs.topos, np.concatenate([grid, tts]))
    aa = ps.altaz()
    alt_all = aa[0].degrees
    n = len(grid)
    alt = alt_all[:n]
    at_contacts = dict(zip(keys, map(float, alt_all[n:])))
    az = dict(zip(keys, map(float, aa[1].degrees[n:])))
    sep, rs, rmp, rmu = sep[:n], rs[:n], rmp[:n], rmu[:n]
    on = sep < rs + rmp
    if not on.any():
        return Local("none", "No eclipse at this place", at_contacts, az=az)
    c1, c4 = _roots(grid, sep - (rs + rmp))
    contacts = {"C1": c1[0] if c1 else float(grid[0]), "C4": c4[-1] if c4 else float(grid[-1])}
    t_mx, _ = _vertex_min(grid, sep)
    j = int(np.argmin(np.abs(grid - t_mx)))
    contacts["MAX"] = t_mx
    c2, c3 = _roots(grid, sep - np.abs(rs - rmu))
    if c2 and c3:
        contacts["C2"], contacts["C3"] = c2[0], c3[-1]
    status, up_note, rise, set_ = _up_status(grid, alt, on, obs.horizon_deg, "Sun")
    if status == "none":                            # the geometry still "works" through the Earth: show nothing
        return Local(status, up_note, at_contacts, az=az)
    # the deepest moment seen: the greatest eclipse itself, or, when that comes with the Sun below the horizon,
    # the deepest moment while it is up (at sunrise or sunset); what people there see is reported, as the map does
    mags = np.where(sep < np.abs(rs - rmu), rmu / rs, (rs + rmp - sep) / (2 * rs))
    seen = on & (alt > obs.horizon_deg)
    below = alt[j] <= obs.horizon_deg
    k = int(np.flatnonzero(seen)[np.argmax(mags[seen])]) if below else j
    central = sep[k] < abs(rs[k] - rmu[k])
    mag = float(mags[k])
    obsc = _obscuration(float(sep[k]), float(rs[k]), float(rmu[k] if central else rmp[k]))
    word = ("Annular" if rmu[k] < rs[k] else "Total") if central else "Partial"
    note = f"{word} here, magnitude {mag:.3f}"
    if below:
        contacts["SEEN"] = float(grid[k])
        when = "sunrise" if rise is not None else "sunset"
        note += f" at most, at {when}; {float(mags[j]):.3f} at its deepest, below the horizon"
    elif status != "full":
        note += f"; {up_note[0].lower()}{up_note[1:]}"
    ct = sorted(contacts.items(), key=lambda kv: kv[1])
    ck = [k for k, _ in ct]
    _sp, crs, _rp, cru, cps, cpm = _topo_sun_moon(bodies, obs.topos, np.array([v for _, v in ct]))
    caa = cps.altaz()
    pa = _position_angle(cps, cpm)
    # the contact point lies on the line of centres: toward the Moon's centre, except at the inner contacts of a
    # total eclipse, where the Moon's larger disc touches the Sun's limb on the far side
    pa = np.where(np.isin(ck, ("C2", "C3")) & (cru > crs), (pa + 180.0) % 360.0, pa)
    return Local(status, note, at_contacts, dict(ct), dict(zip(ck, map(float, caa[0].degrees))), float(mag),
                 float(obsc), rise, set_, az=az, contact_az=dict(zip(ck, map(float, caa[1].degrees))),
                 contact_pa=dict(zip(ck, map(float, pa))))


def _position_angle(origin, target) -> np.ndarray:
    """Position angle (degrees, 0-360, from north through east) of apparent position `target` seen from `origin`
    on the sky, from their right ascensions and declinations of date."""
    ra0, dec0, _ = origin.radec("date")
    ra1, dec1, _ = target.radec("date")
    da = ra1.radians - ra0.radians
    d0, d1 = dec0.radians, dec1.radians
    return np.degrees(np.arctan2(np.cos(d1) * np.sin(da),
                                 np.sin(d1) * np.cos(d0) - np.cos(d1) * np.sin(d0) * np.cos(da))) % 360.0


# ---------------------------------------------------------------------------------------------------- catalog values
LUNATION_TT0 = 2451550.09766            # Meeus' lunation 0: the mean new moon of 2000-01-06 (TT), as NASA counts


def lunation(ecl: Eclipse) -> int:
    """NASA's lunation number ("Luna Num"): new moons since 2000-01-06 (Meeus' count, negative before). A solar
    eclipse is at its new moon; a lunar one takes the lunation it falls in, the one begun by the new moon before."""
    x = (ecl.tt - LUNATION_TT0) / SYNODIC_DAYS
    # x is within about 0.05 of a whole number (solar) or of a half (lunar): the true and mean phases differ
    return math.floor(x + 0.5) if ecl.kind == "solar" else math.floor(x)


@dataclass(frozen=True)
class ContactPoint:
    """Where a global contact happens, as the eclipse pages list it.

    Solar: `lat` / `lon` (degrees, geodetic) of the point on the Earth where the contact occurs: the point of the
    Earth's limb nearest the shadow's axis for P1, U1, U4, P4, and the point of greatest eclipse for MAX. Lunar:
    the point with the Moon in the zenith; `pa` (degrees from north through east) is the position angle of the
    Moon's centre seen from the centre of the Earth's shadow, and `axis` (degrees) its distance from it."""
    lat: float
    lon: float
    pa: float | None = None
    axis: float | None = None


def contact_points(ephemeris, ecl: Eclipse) -> dict[str, ContactPoint]:
    """`ContactPoint` of each of the eclipse's global contacts (keyed as `ecl.contacts`). `ephemeris` is the
    EphemerisManager. One array call per body: about 5 ms."""
    keys = [c.key for c in ecl.contacts]
    tts = np.array([c.tt for c in ecl.contacts])
    mid = ts.tt_jd(ecl.tt)
    if ecl.kind == "solar":
        lat, lon = _geodetic(_axis_hit(_shadow(ephemeris.bodies(mid), tts))[1])
        out = {k: ContactPoint(float(a), float(b)) for k, a, b in zip(keys, lat, lon)}
        if ecl.lat is not None:                      # MAX: the point of greatest eclipse, found more carefully
            out["MAX"] = ContactPoint(ecl.lat, ecl.lon)
        return out
    earth, _sun, moon = ephemeris.bodies(mid)
    zen = wgs84.subpoint_of(earth.at(tt_time(tts)).observe(moon).apparent())
    sh, mo, *_ = _lunar_raw(ephemeris.kernel_for(mid), tts)
    east, north = _offsets(sh, mo)
    pa = np.degrees(np.arctan2(east, north)) % 360.0
    axis = np.hypot(east, north)
    return {k: ContactPoint(float(a), float(b), float(p), float(d))
            for k, a, b, p, d in zip(keys, zen.latitude.degrees, zen.longitude.degrees, pa, axis)}


# ---------------------------------------------------------------------------------------------------- tracks
def lunar_track(kernel, bodies, obs: Observer, tt: np.ndarray) -> dict[str, np.ndarray]:
    """A lunar eclipse at TT JDs `tt`: the Moon's offset from the shadow centre
    (`dx` east, `dy` north, degrees, on the tangent plane), the Moon's, penumbra's and umbra's radii (degrees), the
    Moon's altitude and azimuth at the observer, and its parallactic angle `pa` (degrees): how far north on the Moon
    is turned from the zenith direction, positive (clockwise as the observer sees it) west of the meridian. The
    offsets are geocentric on purpose: the shadow on the Moon is the same for every observer; only its tilt in the
    observer's sky (`pa`) changes."""
    sh, mo, mr, pen, umb, _km = _lunar_raw(kernel, tt)
    dx, dy = _offsets(sh, mo)
    earth, _sun, moon = bodies
    app = obs.vantage(earth).at(tt_time(tt)).observe(moon).apparent()
    aa = app.altaz()
    ha, dec, _d = app.hadec()
    h, d, phi = ha.radians, dec.radians, math.radians(obs.lat)
    pa = np.degrees(np.arctan2(np.sin(h), math.tan(phi) * np.cos(d) - np.sin(d) * np.cos(h)))
    return {"dx": dx, "dy": dy, "moon_r": np.degrees(mr), "pen": np.degrees(pen), "umb": np.degrees(umb),
            "alt": aa[0].degrees, "az": aa[1].degrees, "pa": pa}


def solar_track(bodies, lat: float, lon: float, tt: np.ndarray) -> dict[str, np.ndarray]:
    """A solar eclipse seen from (lat, lon) at TT JDs `tt`: the Moon's offset from the
    Sun on the sky (`dx` toward higher azimuth, `dy` up, degrees), the Sun's and Moon's radii (degrees; the Moon's
    for the umbra, as a central phase sees it) and the Sun's altitude and azimuth (degrees)."""
    sep, rs, rmp, rmu, ps, pm = _topo_sun_moon(bodies, wgs84.latlon(lat, lon), tt)
    alt_s, az_s, _ = ps.altaz()
    alt_m, az_m, _ = pm.altaz()
    daz = (az_m.degrees - az_s.degrees + 180.0) % 360.0 - 180.0
    return {"dx": daz * np.cos(np.radians(alt_s.degrees)), "dy": alt_m.degrees - alt_s.degrees, "sun_r": rs,
            "moon_r": rmu, "alt": alt_s.degrees, "az": az_s.degrees}


def shadow_track(bodies, tt: np.ndarray) -> dict[str, np.ndarray]:
    """The Moon's shadow on the Earth at TT JDs `tt`, for the map: `lat` / `lon` of the axis point (where the axis
    meets the Earth, else the nearest point of the limb), `hit` (the axis meets the Earth), `pen_deg` (the penumbra's
    radius as an angle at the Earth's centre, degrees) and `on` (the penumbra touches the Earth)."""
    sh = _shadow(bodies, tt)
    hit, pts, _ = _axis_hit(sh)
    lat, lon = _geodetic(pts)
    on = sh.delta < A_KM + sh.pen
    return {"lat": lat, "lon": lon, "hit": hit, "pen_deg": np.degrees(sh.pen / A_KM), "on": on}
