"""Prayer times for a date range, with rounding and an optional verification (audit trail) per event.

Pure calculation: no GUI and no spreadsheet code. The caller supplies the time-zone offset per day, so the
same code serves an automatic IANA zone (DST, LMT) and a fixed offset.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import numpy as np

from astrowaqt.core import deltat as D
from astrowaqt.core import highlat as H
from astrowaqt.core import prayer
from astrowaqt.core import sun as S
from astrowaqt.core.events import crossings as event_crossings
from astrowaqt.core.observer import Observer
from astrowaqt.core.prayer import ASR_HANAFI, ASR_SHAFII, NAMES
from astrowaqt.core.timescale import CivilDate, civil_scale, day_bounds, jd, to_civil, ts, utc_time, weekday

IMSAK = "Imsak"
EVENTS = (IMSAK, *NAMES)                  # display / log order: Asr II follows Asr I
ROUND_DOWN = {"Sunrise", IMSAK}           # "safe" rounding: the end of Fajr / of suhoor goes earlier
ROUNDINGS = ("none", "nearest", "up", "safe")
PASS_ARCSEC = 1.0                         # |residual| below this: the search found the moment
CHUNK_DAYS = 366                          # days searched at once by `_compute_range` (memory stays small)
WEEKDAY_ABBR = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class Site:
    """The place an export is for."""
    name: str
    country: str
    lat: float
    lon: float
    tz: str                               # IANA name, or "" for a manual offset
    code: str = ""                        # ISO country code, for file names ("Toronto_CA")


@dataclass(frozen=True)
class Setup:
    """Calculation options for one export."""
    fajr_angle: float
    isha_angle: float
    ground_elev_m: float
    observer_elev_m: float
    use_observer_elev: bool
    temperature_c: float
    pressure_hpa: float
    highlat: H.HighLatRule | None = None  # high-latitude rule (see `core.highlat`); None: real times only
    isha_interval_min: float = 0.0        # > 0: Isha is this many minutes after Maghrib, and its angle is not used
    precaution_min: tuple = ()            # ((event name, minutes added), ...), as in `prayer.with_extras`

    def observer(self, site: Site) -> Observer:
        return Observer(site.lat, site.lon, self.ground_elev_m, self.observer_elev_m, self.use_observer_elev,
                        self.temperature_c, self.pressure_hpa)


@dataclass
class SunState:
    """The Sun at an event's exact moment, and how well it meets the rule (the audit check)."""
    condition: str
    target: float                         # degrees (hour angle 0 for Dhuhr)
    used: str                             # geometric | refracted | upper limb, geometric | hour angle
    alt: float
    alt_refracted: float
    az: float
    dec: float
    hour_angle: float
    semidiameter: float
    distance_au: float
    residual_arcsec: float
    # full-log extras
    asr_factor: float | None = None
    asr_dec_noon: float | None = None
    asr_noon_shadow: float | None = None  # in object lengths, from the refracted noon Sun (`prayer.noon_shadow`)
    jd_tt: float = 0.0
    jd_ut1: float = 0.0
    dut1: float | None = None             # UT1 − UTC (s); None outside the UTC era
    ephemeris: str = ""
    # the value the rule is tested on (`measured`; for Dhuhr the refracted altitude) at the whole local minutes just
    # before and after the exact moment: whichever of the two the timetable rounds to
    at_minute_before: float | None = None
    at_minute_after: float | None = None
    estimated: str | None = None          # a high-latitude rule key: the moment is estimated, not a sign to check

    @property
    def measured(self) -> float:
        """The Sun altitude (degrees) the rule looks at: the centre's, the top edge's (Sunrise, Maghrib) or the
        refracted centre's (Asr; also shown for Dhuhr, whose rule is the hour angle)."""
        return _measured(self.used, self.alt, self.alt_refracted, self.semidiameter)

    @property
    def passed(self) -> bool:
        """The search found the moment its rule asks for (an estimated moment has nothing to check: True)."""
        return self.estimated is not None or abs(self.residual_arcsec) < PASS_ARCSEC


@dataclass
class Event:
    """One event of one day: its exact moment, its local date and time, and (verification) the Sun's state."""
    name: str
    t: object | None                      # Skyfield Time, None when the event does not occur
    local_date: CivilDate | None = None
    local_sec: float | None = None        # seconds after local midnight of `local_date`, exact
    sun: SunState | None = None
    derived: bool = False                 # a fixed time from another event, no search: Imsak, Isha as an interval
    added_min: float = 0.0                # precaution minutes in `t`; `sun` is the Sun before them, at its sign
    estimated: str | None = None          # the high-latitude rule that estimated it (a `highlat` key); None: real
    absent: str | None = None             # why it does not occur (a `highlat.ABSENT` key)

    @property
    def occurs(self) -> bool:
        return self.local_sec is not None


@dataclass
class Day:
    """One local calendar day of the export with its zone offset and events by name."""
    date: CivilDate
    offset_h: float
    offset_kind: str                      # fixed | standard | DST | LMT
    events: dict[str, Event] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------- words
def isha_words(angle: float, interval_min: float) -> str:
    """Isha's rule: "Isha 15°", or "Isha 90 min after Maghrib" as an interval."""
    return f"Isha {interval_min:g} min after Maghrib" if interval_min > 0 else f"Isha {angle:g}°"


def precaution_words(precaution_min: tuple) -> str:
    """The precaution minutes in one line, in the day's order, "Dhuhr +4 min, Maghrib +3 min"; "" when none."""
    minutes = dict(precaution_min)
    return ", ".join(f"{n} {minutes[n]:+g} min" for n in NAMES if minutes.get(n))


# ---------------------------------------------------------------------------------------- rounding
def round_seconds(sec: float, name: str, mode: str) -> float:
    """Seconds after midnight, rounded to a whole minute (or unchanged for "none").

    nearest: to the closest minute (30 s up). up: any seconds -> next minute. safe: prayers up, Sunrise and
    Imsak down, so no prayer is shown too early and neither the end of Fajr nor of suhoor too late.
    """
    if mode == "none":
        return sec
    m = sec / 60.0
    eps = 1e-6                                       # 12:00:00.000 stays 12:00 in every mode
    if mode == "nearest":
        r = math.floor(m + 0.5)
    elif mode == "up" or (mode == "safe" and name not in ROUND_DOWN):
        r = math.ceil(m - eps)
    else:
        r = math.floor(m + eps)
    return r * 60.0


def rounding_direction(name: str, mode: str) -> str:
    """How `round_seconds` moves this event in this mode: "none", "nearest", "up" or "down" (for the log)."""
    if mode == "none":
        return "none"
    if mode == "nearest":
        return "nearest"
    return "down" if (mode == "safe" and name in ROUND_DOWN) else "up"


# ---------------------------------------------------------------------------------------- dates
def next_day(c: CivilDate) -> CivilDate:
    """The next calendar day (Julian before 1582-10-15, so 4 Oct 1582 is followed by 15 Oct)."""
    n = to_civil(ts.tt_jd(utc_time(CivilDate(c.year, c.month, c.day, 12), 0).tt + 1.0), 0)
    return CivilDate(n.year, n.month, n.day)


def iter_days(start: CivilDate, end: CivilDate):
    """Every calendar day from `start` to `end` inclusive (time of day ignored)."""
    d = CivilDate(start.year, start.month, start.day)
    stop = (end.year, end.month, end.day)
    while (d.year, d.month, d.day) <= stop:
        yield d
        d = next_day(d)


def count_days(start: CivilDate, end: CivilDate) -> int:
    """Number of days from `start` to `end` inclusive, from the Julian Dates of their noons (calendar-safe)."""
    a = utc_time(CivilDate(start.year, start.month, start.day, 12), 0).tt
    b = utc_time(CivilDate(end.year, end.month, end.day, 12), 0).tt
    return int(round(b - a)) + 1


def month_end(year: int, month: int) -> CivilDate:
    """The last day of a month: the day before the first of the next month."""
    nxt = CivilDate(year + month // 12, month % 12 + 1, 1)
    d = to_civil(ts.tt_jd(utc_time(CivilDate(nxt.year, nxt.month, 1, 12), 0).tt - 1.0), 0)
    return CivilDate(d.year, d.month, d.day)


def weekday_index(c: CivilDate) -> int:
    """0 = Monday ... 6 = Sunday (Julian or Gregorian, as the date is shown)."""
    return weekday(c.year, c.month, c.day)


def weekday_name(c: CivilDate) -> str:
    """"Mon" ... "Sun"."""
    return WEEKDAY_ABBR[weekday_index(c)]


def is_friday(c: CivilDate) -> bool:
    return weekday_index(c) == 4


def python_date(c: CivilDate) -> date | None:
    """A spreadsheet date for Gregorian dates from 1900 (Excel's range); None before that."""
    if c.year < 1900:
        return None
    return date(c.year, c.month, c.day)


# ---------------------------------------------------------------------------------------- calculation
def _local(t, off: float) -> tuple[CivilDate, float]:
    """Skyfield Time -> (local date, seconds after local midnight) at offset `off` hours."""
    c = to_civil(t, off)
    return CivilDate(c.year, c.month, c.day), c.hour * 3600 + c.minute * 60 + c.second


def _sun_state(bodies, obs: Observer, t, name: str, setup: Setup, dec_noon: float | None, eph_name: str,
               estimated: str | None = None) -> SunState:
    """The Sun's state at one event (day-by-day path); the batched path computes the same values for many events
    at once. Both hand them to `_state_from`, which applies the event's rule."""
    earth, sun, _ = bodies
    app = obs.vantage(earth).at(t).observe(sun).apparent()
    alt, az, dist = app.altaz()
    alt_r = S.seen_altitude(float(alt.degrees), obs)
    ha = (app.hadec()[0].hours * 15.0 + 180.0) % 360.0 - 180.0           # wrapped to [-180°, 180°)
    dec = float(app.radec(epoch="date")[1].degrees)
    sd = S.sun_semidiameter_deg(float(dist.km))
    dut1 = float(t.dut1) if civil_scale(t) == "UTC" else float("nan")
    return _state_from(name, setup, obs, estimated, float(alt.degrees), alt_r, float(az.degrees), dec, float(ha), sd,
                       float(dist.au), dec_noon, float(t.tt), float(t.ut1), dut1, eph_name)


def compute(site: Site, setup: Setup, start: CivilDate, end: CivilDate, ephemeris,
            offset_for: Callable[[CivilDate], tuple[float, str]], imsak_min: int | None = 10,
            with_sun: bool = False, progress: Callable[[int, int], None] | None = None,
            cancelled: Callable[[], bool] | None = None) -> list[Day]:
    """All prayer events (and Imsak when `imsak_min` is set) for each day from `start` to `end` inclusive.

    `offset_for(day)` -> (UTC offset in hours, kind) for that local day (DST and LMT change it).
    `with_sun` adds the Sun's state and the residual check to every searched event (the verification sheet).
    Raises InterruptedError when `cancelled()` turns true.

    Searches whole stretches of up to a year at once (`_compute_range`): the same rules and search windows as
    `prayer.compute_prayers`, about 40 times faster than day by day. A stretch that crosses the edge of an
    ephemeris file is computed day by day instead.
    """
    days = list(iter_days(start, end))
    total = len(days)
    out: list[Day] = []
    for i in range(0, total, CHUNK_DAYS):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        chunk = days[i:i + CHUNK_DAYS]

        def sub(k: int, _n: int, base=i) -> None:
            if progress:
                progress(base + k, total)
        try:
            same_file = (ephemeris.coverage_for(utc_time(chunk[0], 0)).path
                         == ephemeris.coverage_for(utc_time(chunk[-1], 0)).path)
        except Exception:  # noqa: BLE001 - let the daily path raise the ephemeris error for the user
            same_file = False
        if same_file:
            out += _compute_range(site, setup, chunk, ephemeris, offset_for, imsak_min, with_sun, sub, cancelled)
        else:
            out += compute_daily(site, setup, chunk[0], chunk[-1], ephemeris, offset_for, imsak_min, with_sun,
                                 sub, cancelled)
    if progress:
        progress(total, total)
    return out


def _with_imsak(day: Day, imsak_min: int | None) -> None:
    """Add Imsak (Fajr minus `imsak_min` minutes, wrapped into the same local day) when it is requested."""
    if imsak_min is None:
        return
    fajr = day.events["Fajr"]
    if fajr.occurs:
        sec = fajr.local_sec - imsak_min * 60.0
        day.events[IMSAK] = Event(IMSAK, ts.tt_jd(fajr.t.tt - imsak_min / 1440.0), fajr.local_date,
                                  sec if sec >= 0 else sec + 86400.0, derived=True)
    else:
        day.events[IMSAK] = Event(IMSAK, None, derived=True)


def _add_events(day: Day, signs: dict, states: dict, estimated: dict, absent: dict, setup: Setup) -> None:
    """Fill `day` with its events from the Sun's signs (`signs`: name -> Skyfield Time or None, `states`: name ->
    SunState at the sign), moved by the Isha interval and the precaution minutes of `setup` as for a single day
    (`prayer.with_extras`). Used by both the batched and the day-by-day path."""
    minutes = dict(setup.precaution_min)
    moved = prayer.with_extras({n: float(t.tt) if t is not None else None for n, t in signs.items()}, estimated,
                               absent, setup.isha_interval_min, minutes)
    for name in NAMES:
        t = signs[name]
        if name in moved:
            t = ts.tt_jd(moved[name]) if moved[name] is not None else None
        derived = name == "Isha" and setup.isha_interval_min > 0
        if t is None:
            day.events[name] = Event(name, None, absent=absent.get(name), derived=derived)
            continue
        ld, ls = _local(t, day.offset_h)
        day.events[name] = Event(name, t, ld, ls, None if derived else states.get(name), derived=derived,
                                 added_min=float(minutes.get(name, 0.0)), estimated=estimated.get(name))


def hourly_nutation(lo: float, hi: float):
    """IAU 2000A nutation computed once per hour over [lo, hi] and interpolated: the full series (1,300+ terms)
    for every search sample was most of the run time. Its shortest notable periods are days, so the hourly grid
    is accurate to micro-arcseconds, far below the searches' 1 ms (about 15 mas of the Sun's motion)."""
    from skyfield.nutationlib import iau2000a_radians
    grid = np.arange(lo - 1 / 24, hi + 2 / 24, 1 / 24)
    dpsi, deps = iau2000a_radians(ts.tt_jd(grid))

    def apply(t) -> None:
        tt = t.tt
        t._nutation_angles_radians = (np.interp(tt, grid, dpsi), np.interp(tt, grid, deps))
    return apply


# Below this gap (degrees) between the refracted noon altitude and the Asr altitude, the Asr shadow is reached
# within minutes of noon (only where the Sun barely rises), and the export searches that day on its own.
ASR_NEAR_NOON_DEG = 1.0


def discrete(t0: float, t1: float, f, step: float):
    """`find_discrete` over TT Julian Dates [t0, t1]; returns (TT array, state array) as plain numpy arrays."""
    from skyfield.searchlib import find_discrete
    f.step_days = step
    times, values = find_discrete(ts.tt_jd(t0), ts.tt_jd(t1), f)
    return np.asarray(times.tt, dtype=float).reshape(-1), np.asarray(values).reshape(-1)


def _compute_range(site: Site, setup: Setup, days: list[CivilDate], ephemeris, offset_for, imsak_min, with_sun,
                   progress, cancelled) -> list[Day]:
    """`compute_prayers` for many consecutive days with one search per event type over the whole stretch."""
    from skyfield.nutationlib import iau2000b_radians

    obs = setup.observer(site)
    n = len(days)
    offs, kinds, t0s, t1s = [], [], [], []
    for d in days:
        off, kind = offset_for(CivilDate(d.year, d.month, d.day, 12))
        a, b = day_bounds(d, off)
        offs.append(off)
        kinds.append(kind)
        t0s.append(float(a.tt))
        t1s.append(float(b.tt))
    t0s, t1s = np.array(t0s), np.array(t1s)
    lo, hi = t0s[0] - 0.75, t1s[-1] + 0.75                  # covers Fajr (t0 - 0.5) and Isha (t1 + 0.5) windows
    earth, sun, _ = ephemeris.bodies(ts.tt_jd((t0s[0] + t1s[-1]) / 2))
    vantage = obs.vantage(earth)
    steps = 7
    done = [0]

    def tick():
        """One of the `steps` search stages finished: check for cancel, report progress."""
        done[0] += 1
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        progress(int(n * done[0] / steps), n)

    # Dhuhr: meridian transits (skyfield's meridian_transits, as `sun.transits`)
    from skyfield.almanac import meridian_transits
    f_tr = meridian_transits(S.bodies_eph((earth, sun, None)), sun, obs.topos)
    tr_t, tr_v = discrete(lo, hi, f_tr, f_tr.step_days)
    up_transits = tr_t[tr_v == 1]
    tick()

    # Sunrise / Maghrib: upper limb on the horizon, semidiameter from the solar day's noon (as `compute_prayers`)
    noon_app = vantage.at(ts.tt_jd(up_transits)).observe(sun).apparent()
    h_noon = obs.horizon_deg - np.degrees(np.arcsin(S.SUN_RADIUS_KM / noon_app.distance().km))
    between = (up_transits[1:] + up_transits[:-1]) / 2       # about the lower transits: where solar days meet

    def above_horizon(tt):
        """Upper limb's height (degrees) above its solar day's horizon at each TT; > 0 when the Sun is up."""
        t = ts.tt_jd(tt)
        t._nutation_angles_radians = iau2000b_radians(t)
        return vantage.at(t).observe(sun).apparent().altaz()[0].degrees - h_noon[np.searchsorted(between, tt)]
    # Bracketed between transits, not sampled: a 6-hour grid missed nights shorter than its step (Alta in May)
    rises, sets = S.bracketed_crossings(above_horizon, np.concatenate(([lo], tr_t, [hi])))
    tick()

    # Fajr / Isha: altitude crossings (as `events.crossings` on the airless altitude)
    alt_fn = S.sun_alt_fn((earth, sun, None), obs)
    nut = hourly_nutation(lo, hi)

    def crossings(threshold: float):
        """Every crossing of an airless altitude over the whole stretch (Fajr / Isha)."""
        def f(t):
            nut(t)
            return (alt_fn(t) > threshold).astype(int)
        return discrete(lo, hi, f, 1 / 96)
    fj_t, fj_v = crossings(-setup.fajr_angle)
    tick()
    is_t, is_v = (fj_t, fj_v) if setup.isha_angle == setup.fajr_angle else crossings(-setup.isha_angle)
    tick()

    # The searches return every event of the stretch in one sorted array; these pick a day's event from it.
    def first_in(arr, a, b):
        """The first value of sorted `arr` in [a, b], or None."""
        i = np.searchsorted(arr, a, side="left")
        return arr[i] if i < len(arr) and arr[i] <= b else None

    def last_in(arr, a, b):
        """The last value of sorted `arr` in [a, b], or None."""
        i = np.searchsorted(arr, b, side="right") - 1
        return arr[i] if i >= 0 and arr[i] >= a else None

    noons = [first_in(up_transits, t0s[k], t1s[k]) for k in range(n)]
    have = np.array([x is not None for x in noons])
    noon_tt = np.array([x for x in noons if x is not None])
    # Asr: target from each day's noon declination, the noon shadow from the refracted noon Sun; tested on the
    # refracted altitude (as compute_prayers and `prayer.asr_altitude` with the air)
    dec_noon = np.full(n, np.nan)
    if len(noon_tt):
        dec_noon[have] = vantage.at(ts.tt_jd(noon_tt)).observe(sun).apparent().radec(epoch="date")[1].degrees
    asr_fn = S.sun_alt_fn((earth, sun, None), obs, refracted=True)
    asr = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        noon_alt = S.refract_deg(90.0 - np.abs(obs.lat - dec_noon), obs.temperature_c, obs.pressure_hpa)
        noon_shadow = 1.0 / np.tan(np.radians(noon_alt))
    for factor, name in ((1.0, ASR_SHAFII), (2.0, ASR_HANAFI)):
        target = np.degrees(np.arctan(1.0 / (factor + noon_shadow)))
        # |φ − δ| ≥ 90°: the Sun's centre stays down at noon, no shadow and no Asr (as `prayer.compute_prayers`)
        target[np.abs(obs.lat - dec_noon) >= 90.0] = np.nan
        noon_k = np.flatnonzero(have)

        def g(t, target=target, noon_k=noon_k):
            """Above the Asr altitude of the day whose noon is the last one before t? (0 / 1 per sample)"""
            if not len(noon_k):
                return np.zeros(np.shape(t.tt), dtype=int)
            j = np.clip(np.searchsorted(noon_tt, t.tt, side="right") - 1, 0, len(noon_k) - 1)
            nut(t)
            return (asr_fn(t) > target[noon_k[j]]).astype(int)
        # One down-crossing per afternoon, hours from the morning's up-crossing: a 15-minute grid cannot miss it,
        # and the root is refined to the same 1 ms as the day-by-day search (which samples every 5 minutes).
        a_t, a_v = discrete(lo, hi, g, 1 / 96)
        asr[name] = (a_t[a_v == 0], target)
        tick()

    fajr_up, isha_down = fj_t[fj_v == 1], is_t[is_v == 0]
    times: list[list[tuple[str, float | None]]] = []
    for k in range(n):
        noon = noons[k]
        ev = {"Dhuhr": noon}
        if noon is not None:
            ev["Sunrise"] = last_in(rises, noon - prayer.HALF_DAY, noon)      # around noon, as `compute_prayers`
            ev["Maghrib"] = first_in(sets, noon, noon + prayer.HALF_DAY)
            ev["Fajr"] = last_in(fajr_up, t0s[k] - 0.5, noon)
            ev["Isha"] = first_in(isha_down, noon, t1s[k] + 0.5)
            for name in (ASR_SHAFII, ASR_HANAFI):
                target_k = asr[name][1][k]
                # no Asr this day (NaN target): the switch from the day before's target at noon is no crossing
                if not np.isfinite(target_k):
                    ev[name] = None
                elif noon_alt[k] - target_k < ASR_NEAR_NOON_DEG:
                    # The Sun barely clears the horizon (polar edge): Asr can come minutes after noon, inside one
                    # step of the 15-minute grid, so search this day from noon as `compute_prayers` does.
                    at, up = event_crossings(asr_fn, ts.tt_jd(noon), ts.tt_jd(t1s[k]), target_k, step_days=1 / 288)
                    downs = [float(at[i].tt) for i in range(len(at)) if not up[i]]
                    ev[name] = downs[0] if downs else None
                else:
                    ev[name] = first_in(asr[name][0], noon, t1s[k])
        times.append([(name, ev.get(name)) for name in NAMES])

    # High latitudes: the same rules as `prayer.compute_prayers`, from the same cached season, so both agree
    marks: list[dict] = [{} for _ in range(n)]
    lose = setup.highlat is not None and H.can_lose_signs(obs.lat, setup.fajr_angle, setup.isha_angle)
    for k in range(n):
        raw = dict(times[k])
        if None in raw.values() or lose:
            res = H.resolve((earth, sun, None), obs, setup.fajr_angle, setup.isha_angle, setup.highlat,
                            raw["Dhuhr"], raw)
            times[k] = [(name, res[name].tt if (raw[name] is None or res[name].estimated) else raw[name])
                        for name in NAMES]
            marks[k] = {name: (r.estimated, r.absent) for name, r in res.items()}

    # Sun at every event, in one batch (the verification sheet)
    states: dict[tuple[int, str], SunState] = {}
    if with_sun:
        keys = [(k, name, tt) for k in range(n) for name, tt in times[k] if tt is not None]
        if keys:
            T = ts.tt_jd(np.array([tt for _k, _n, tt in keys]))
            nut(T)
            app = vantage.at(T).observe(sun).apparent()
            alt, az, dist = app.altaz()
            alt_r = S.refract_deg(alt.degrees, obs.temperature_c, obs.pressure_hpa)
            ha = (app.hadec()[0].hours * 15.0 + 180.0) % 360.0 - 180.0
            dec = app.radec(epoch="date")[1].degrees
            sd = np.degrees(np.arcsin(S.SUN_RADIUS_KM / dist.km))
            try:
                eph_name = ephemeris.coverage_for(ts.tt_jd(t0s[0])).path.name
            except Exception:  # noqa: BLE001 - informative only
                eph_name = ""
            dut1 = np.asarray(T.dut1, dtype=float)
            for i, (k, name, tt) in enumerate(keys):
                est = marks[k].get(name, (None, None))[0]
                states[(k, name)] = _state_from(name, setup, obs, est, float(alt.degrees[i]), float(alt_r[i]),
                                                float(az.degrees[i]), float(dec[i]), float(ha[i]), float(sd[i]),
                                                float(dist.au[i]), float(dec_noon[k]), tt, float(T.ut1[i]),
                                                float(dut1[i]), eph_name)
    tick()

    out: list[Day] = []
    for k, d in enumerate(days):
        day = Day(d, offs[k], kinds[k])
        _add_events(day, {name: ts.tt_jd(tt) if tt is not None else None for name, tt in times[k]},
                    {name: states.get((k, name)) for name in NAMES},
                    {name: m[0] for name, m in marks[k].items() if m[0]},
                    {name: m[1] for name, m in marks[k].items() if m[1]}, setup)
        _with_imsak(day, imsak_min)
        out.append(day)
    if with_sun:
        _minute_altitudes([e for day in out for e in day.events.values()], vantage, sun, obs, nut)
    return out


def _measured(used: str, alt: float, alt_r: float, sd: float) -> float:
    """The altitude (degrees) a rule of kind `used` (`SunState.used`) looks at."""
    if used == "geometric":
        return alt
    return alt + sd if "limb" in used else alt_r


def _minute_altitudes(events: list[Event], vantage, sun, obs: Observer, prepare=None) -> None:
    """Fill `at_minute_before` and `at_minute_after` of every event that has a Sun state, in one batch.
    `prepare(T)` is called on the Time array first (the batched path's nutation shortcut)."""
    found = [e for e in events if e.sun is not None]
    if not found:
        return
    before = np.array([e.t.tt - (e.local_sec % 60.0) / 86400.0 for e in found])
    T = ts.tt_jd(np.concatenate([before, before + 60.0 / 86400.0]))
    if prepare:
        prepare(T)
    app = vantage.at(T).observe(sun).apparent()
    alt, _az, dist = app.altaz()
    alt_r = S.refract_deg(alt.degrees, obs.temperature_c, obs.pressure_hpa)
    sd = np.degrees(np.arcsin(S.SUN_RADIUS_KM / dist.km))
    n = len(found)
    for i, e in enumerate(found):
        a, b = (float(_measured(e.sun.used, alt.degrees[j], alt_r[j], sd[j])) for j in (i, n + i))
        e.sun.at_minute_before, e.sun.at_minute_after = a, b


def _state_from(name, setup: Setup, obs: Observer, estimated, alt, alt_r, az, dec, ha, sd, dist_au, dec_noon, tt,
                ut1, dut1, eph_name) -> SunState:
    """Build the SunState of one event from the Sun's values at its moment: pick the event's rule (condition,
    target, which value it is tested on) and compute the residual = achieved − target in arcseconds.

    An `estimated` event (a high-latitude rule key) is not a sign of the Sun: its condition names the rule and it
    has no residual to check (`SunState.estimated`).
    `dut1` is reported only inside the UTC era (UT1 − UTC has no meaning outside it); NaN is accepted for "none".
    """
    factor = None
    if estimated:
        t = ts.tt_jd(tt)
        utc = civil_scale(t) == "UTC" and not math.isnan(dut1)
        cond = f"Estimated: {H.estimate_label(estimated, name, obs.lat)} ({H.rule_name(estimated)})"
        return SunState(cond, float("nan"), "estimated", alt, alt_r, az % 360.0, dec, ha, sd, dist_au, 0.0,
                        jd_tt=tt, jd_ut1=ut1, dut1=dut1 if utc else None, ephemeris=eph_name, estimated=estimated)
    if name in ("Fajr", "Isha"):
        angle = setup.fajr_angle if name == "Fajr" else setup.isha_angle
        cond, target, used, got = f"Sun {angle:g}° below the horizon", -angle, "geometric", alt
    elif name in ("Sunrise", "Maghrib"):
        cond, target, used, got = "Top of the Sun touches the horizon", obs.horizon_deg, "upper limb, geometric", alt + sd
    elif name == "Dhuhr":
        cond, target, used, got = "Sun crosses the meridian (noon)", 0.0, "hour angle", ha
    else:
        factor = 1.0 if name == ASR_SHAFII else 2.0
        cond = f"Shadow = {factor:g}× height + noon shadow"
        target = prayer.asr_altitude(obs.lat, dec_noon, factor, obs.temperature_c, obs.pressure_hpa)
        used, got = "refracted", alt_r
    t = ts.tt_jd(tt)
    utc = civil_scale(t) == "UTC" and not math.isnan(dut1)
    return SunState(cond, target, used, alt, alt_r, az % 360.0, dec, ha, sd, dist_au, (got - target) * 3600.0,
                    asr_factor=factor, asr_dec_noon=dec_noon if factor else None,
                    asr_noon_shadow=(prayer.noon_shadow(obs.lat, dec_noon, obs.temperature_c, obs.pressure_hpa)
                                     if factor else None), jd_tt=tt, jd_ut1=ut1,
                    dut1=dut1 if utc else None, ephemeris=eph_name)


def compute_daily(site: Site, setup: Setup, start: CivilDate, end: CivilDate, ephemeris,
                  offset_for: Callable[[CivilDate], tuple[float, str]], imsak_min: int | None = 10,
                  with_sun: bool = False, progress: Callable[[int, int], None] | None = None,
                  cancelled: Callable[[], bool] | None = None) -> list[Day]:
    """Day by day with `prayer.compute_prayers` (the single-day code). Slower; the reference for tests."""
    obs = setup.observer(site)
    total = count_days(start, end)
    out: list[Day] = []
    for i, d in enumerate(iter_days(start, end)):
        if cancelled and cancelled():
            raise InterruptedError("export cancelled")
        noon_c = CivilDate(d.year, d.month, d.day, 12)
        off, kind = offset_for(noon_c)
        bodies = ephemeris.bodies(utc_time(noon_c, off))
        # the Sun's signs alone: the interval and the precaution minutes are added after the audit (`_add_events`)
        evs = {e.name: e for e in prayer.compute_prayers(bodies, obs, noon_c, off, setup.fajr_angle, setup.isha_angle,
                                                         highlat=setup.highlat)}
        dec_noon = S.sun_dec_deg(bodies, obs, evs["Dhuhr"].time) if evs["Dhuhr"].time is not None else None
        day = Day(d, off, kind)
        eph_name = ""
        if with_sun:
            try:
                eph_name = ephemeris.coverage_for(utc_time(noon_c, off)).path.name
            except Exception:  # noqa: BLE001 - informative only
                eph_name = ""
        states = {n: _sun_state(bodies, obs, e.time, n, setup, dec_noon, eph_name, e.estimated)
                  for n, e in evs.items() if e.time is not None} if with_sun else {}
        _add_events(day, {n: evs[n].time for n in NAMES}, states, {n: e.estimated for n, e in evs.items() if e.estimated},
                    {n: e.absent for n, e in evs.items() if e.absent}, setup)
        _with_imsak(day, imsak_min)
        if with_sun:
            _minute_altitudes(list(day.events.values()), obs.vantage(bodies[0]), bodies[1], obs)
        out.append(day)
        if progress:
            progress(i + 1, total)
    return out


def sun_declination_approx(jd_ut: np.ndarray) -> np.ndarray:
    """The Sun's apparent declination in degrees from Meeus' low-accuracy solar coordinates (Astronomical
    Algorithms ch. 25, about 0.01°), for Julian Dates (UT is close enough). No ephemeris: for quick notes only."""
    t = (np.asarray(jd_ut, dtype=float) - 2451545.0) / 36525.0
    l0 = 280.46646 + 36000.76983 * t
    m = np.radians(357.52911 + 35999.05029 * t)
    c = (1.914602 - 0.004817 * t) * np.sin(m) + (0.019993 - 0.000101 * t) * np.sin(2 * m) + 0.000289 * np.sin(3 * m)
    om = np.radians(125.04 - 1934.136 * t)
    lam = np.radians(l0 + c - 0.00569 - 0.00478 * np.sin(om))
    eps = np.radians(23.439291 - 0.0130042 * t + 0.00256 * np.cos(om))
    return np.degrees(np.arcsin(np.sin(eps) * np.sin(lam)))


def days_without(lat: float, start: CivilDate, end: CivilDate, fajr_angle: float, isha_angle: float) -> dict[str, int]:
    """About how many days of the range have no Fajr, no Isha (the Sun never sinks that far below the horizon)
    and no sunrise (midnight Sun or polar night), from the noon declination of each day: {"Fajr": n, "Isha": n,
    "Sunrise": n}. An estimate for a note to the user (within a day or so at the edges of a season); the
    export itself searches every day."""
    a = utc_time(CivilDate(start.year, start.month, start.day, 12), 0).tt
    n = count_days(start, end)
    dec = sun_declination_approx(a + np.arange(n))
    # the Sun's altitude at its lowest (lower transit) and highest (noon), airless, degrees
    low = -(90.0 - np.abs(lat + dec))
    high = 90.0 - np.abs(lat - dec)
    rise_limit = -0.833                                     # upper limb with standard refraction, sea level
    return {"Fajr": int(np.sum(low > -fajr_angle)), "Isha": int(np.sum(low > -isha_angle)),
            "Sunrise": int(np.sum((low > rise_limit) | (high < rise_limit)))}


def event_jd(e: Event) -> float | None:
    """Julian Date of the event on the civil clock (UTC or UT1); None when it does not occur."""
    return jd(e.t) if e.t is not None else None


def delta_t_info(e: Event) -> tuple[float, str] | None:
    """(ΔT in seconds, its source label) at the event; None when it does not occur."""
    if e.t is None:
        return None
    return float(e.t.delta_t), D.delta_t_source(e.t).label


def utc_label(e: Event) -> tuple[CivilDate, float] | None:
    """The event in the civil time scale (UTC, or UT1 outside the UTC era): (date, seconds of day)."""
    if e.t is None:
        return None
    c = to_civil(e.t, 0)
    return CivilDate(c.year, c.month, c.day), c.hour * 3600 + c.minute * 60 + c.second


def scale_of(e: Event) -> str:
    """"UTC" or "UT1" for the event's moment; "" when it does not occur."""
    return civil_scale(e.t) if e.t is not None else ""
