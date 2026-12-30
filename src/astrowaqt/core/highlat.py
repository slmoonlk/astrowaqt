"""Prayer times where the Sun's signs fail: high latitudes (from about 48.6°) and the polar regions (beyond 66.6°).

Two cases, decided day by day from what the Sun actually does (not from the latitude alone):

* Rule A, no twilight sign: the Sun rises and sets, but at night it never gets down to the Fajr or Isha angle (or
  the real time jumps by more than 10 minutes from the day before or after, "disturbed", just before the sign
  disappears). Default: **local relative estimation**, the method of M. Odeh's paper (ICOP, Brussels 2009) adopted
  by the Muslim World League's Fiqh Council committee (Mecca, 1 August 2009). Isha comes at the average share of
  the night that Isha takes on this place's days that have it, Fajr likewise before sunrise, and a ramp of 5
  minutes a day leads from the last real time to the estimate (and back at the end of the season).
* Rule B, no sunrise or no sunset (polar day or night). Default: **as at 45°**, the Fiqh Council's Resolution 6
  (9th session, 1406 AH / 1986), endorsed by the European Council for Fatwa and Research (Resolution 2/12): the
  times of the same date at latitude 45° (same hemisphere, same longitude).

The calculation runs over a season (about 600 days around the hemisphere's summer solstice) once per place,
angles and rule (`season`, cached), indexed by solar noon, so it does not depend on the time zone: every caller
looks up the same values (`resolve`) and always agree.

All times are TT Julian Dates (floats); NaN inside the arrays, None outside, where an event does not occur.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
from skyfield.nutationlib import iau2000b_radians

from . import sun as S
from .observer import Observer
from .timescale import ts

# --------------------------------------------------------------------------------------------- the rule
TWILIGHT_RULES = {                     # key -> label: rule A, Fajr / Isha without a twilight sign
    "local_relative": "Local relative (MWL 2009)",
    "nearest_day": "Nearest day (MWL 1982)",
    "seventh": "One-seventh of the night",
    "middle": "Middle of the night",
    "off": "Real times only",
}
POLAR_RULES = {                        # key -> label: rule B, no sunrise or no sunset
    "as_45": "As at 45° (MWL 1986 / ECFR)",
    "nearest_day": "Nearest day",
    "makkah": "Makkah intervals",
    "off": "Real times only",
}
TWILIGHT_HELP = {                      # key -> one plain sentence describing the rule
    "local_relative": "The share of the night that Isha and Fajr take on this place's normal nights. Recommended.",
    "nearest_day": "The times of the nearest day the twilight was still seen.",
    "seventh": "Isha one-seventh of the night after sunset, Fajr one-seventh before sunrise.",
    "middle": "Isha and Fajr both at the middle of the night, between sunset and sunrise.",
    "off": "The Sun's real times; a day without them says \"Twilight all night\".",
}
POLAR_HELP = {
    "as_45": "On days the Sun does not rise or set, the times of a place at 45° on the same date. Recommended.",
    "nearest_day": "The times of the nearest day the Sun rose and set (before or after).",
    "makkah": "Makkah's gaps from Dhuhr, applied to this place's Dhuhr.",
    "off": "The Sun's real times; a day without them says \"Doesn't set\" or \"Doesn't rise\".",
}
POLAR_SCOPES = {"days": "When needed: only days without sunrise or sunset (real times otherwise)",
                "all": "All year: every day beyond 66.6° (no jumps)"}
ANGLE_CHOICES = {                     # key -> label: the Fajr / Isha angles used from 48.6°
    "mine": "My angles",
    "18": "18° (Odeh / MWL)",
}
HIGH_LAT = 48.6                        # degrees: where 18° twilight first lasts all night (the paper's first zone)
REF_ANGLE = 18.0                       # degrees: the angle the paper and the MWL rulings were worked out at
RAMPED = ("local_relative", "seventh", "middle")   # rules whose start and end the ramp smooths

POLAR_LAT = 66.6                       # the polar zone of the paper and the Fiqh Council (the Arctic circle, rounded)
TILT = 23.44                           # the Earth's axial tilt (degrees): the Sun's highest declination
REF_LAT = 45.0                         # the Fiqh Council's reference latitude
MAKKAH = (21.422487, 39.826206)        # the Kaaba (latitude, longitude)
STEP_MIN = 5.0                         # the ramp: minutes a day (the paper, step 3)
DISTURBED_MIN = 10.0                   # a real time that jumps more than this from a neighbouring day (step 2)
TROPICAL_YEAR = 365.2422
JUNE_SOLSTICE_2000 = 2451717.0         # TT JD near the June solstice of 2000 (21 June, 01:48 UT): season anchor
SEASON_HALF = TROPICAL_YEAR / 2        # the shares are averaged over the year centred on the summer solstice
SCAN_HALF = 300.0                      # days scanned each side of it: a polar night run of up to ~170 days fits
TOL_DAYS = 1e-8                        # root precision, about 1 ms (as the searches of `prayer` and the exports)

EVENTS = ("Fajr", "Sunrise", "Dhuhr", "Asr I", "Asr II", "Maghrib", "Isha")   # as `prayer.NAMES`


@dataclass(frozen=True)
class HighLatRule:
    """How missing Fajr / Isha (rule A) and missing sunrise / sunset days (rule B) are estimated. Hashable, so it
    can be part of a cache key (the prayer options)."""
    twilight: str = "local_relative"   # a key of TWILIGHT_RULES
    ramp: bool = True                  # rule A: 5 minutes a day from the last real time to the estimate
    disturbed: bool = True             # rule A: a real Fajr / Isha jumping > 10 min from its neighbours is replaced
    polar: str = "as_45"               # a key of POLAR_RULES
    polar_scope: str = "days"          # a key of POLAR_SCOPES
    angles: str = "mine"               # a key of ANGLE_CHOICES: "18" uses 18° for Fajr and Isha from 48.6°

    @property
    def off(self) -> bool:
        return self.twilight == "off" and self.polar == "off"


OFF = HighLatRule("off", False, False, "off", "days")


def rule_from(value) -> HighLatRule | None:
    """A HighLatRule from a saved tuple / dict / rule (unknown keys fall back to the defaults); None for None."""
    if value is None or isinstance(value, HighLatRule):
        return value
    base = HighLatRule()
    d = dict(zip(("twilight", "ramp", "disturbed", "polar", "polar_scope"), value)) if isinstance(
        value, (tuple, list)) else dict(value)
    tw = d.get("twilight", base.twilight)
    po = d.get("polar", base.polar)
    sc = d.get("polar_scope", base.polar_scope)
    an = str(d.get("angles", base.angles))
    return HighLatRule(tw if tw in TWILIGHT_RULES else base.twilight, bool(d.get("ramp", base.ramp)),
                       bool(d.get("disturbed", base.disturbed)), po if po in POLAR_RULES else base.polar,
                       sc if sc in POLAR_SCOPES else base.polar_scope, an if an in ANGLE_CHOICES else base.angles)


def angles_for(rule: HighLatRule | None, lat: float, fajr: float, isha: float) -> tuple[float, float]:
    """(Fajr, Isha) angles in degrees used at latitude `lat`: 18° and 18° where the rule asks for them and |lat| is
    48.6° or more, the user's own angles otherwise."""
    if rule is not None and rule.angles == "18" and abs(lat) >= HIGH_LAT:
        return REF_ANGLE, REF_ANGLE
    return float(fajr), float(isha)


def zone(lat: float) -> str:
    """The latitude zone of the paper: "temperate" (below 48.6°), "high" (48.6° to 66.6°) or "polar"."""
    a = abs(lat)
    return "temperate" if a < 48.6 else "high" if a < POLAR_LAT else "polar"


def can_lose_signs(lat: float, fajr: float, isha: float) -> bool:
    """True where some day of the year can lack Fajr, Isha, sunrise or sunset at these angles: the Sun's lowest
    point at solar midnight in summer is 90° − |lat| − 23.44° below the horizon (1° margin for refraction, dip
    and the ellipse of the orbit)."""
    return abs(lat) > 90.0 - TILT - max(fajr, isha) - 1.0


# ------------------------------------------------------------------------------------- one season, one place
@dataclass
class Scan:
    """The Sun's events of each solar day of a season at one place, as TT JD arrays (NaN: does not occur).

    Day k runs around its upper transit `noon[k]`: Fajr and sunrise lie between the lower transit before it and
    noon, Asr, sunset and Isha between noon and the lower transit after it (the Sun's altitude only rises, then
    only falls, so each has at most one root there: none is missed, however short the night)."""
    noon: np.ndarray
    low_before: np.ndarray
    low_after: np.ndarray
    alt_noon: np.ndarray               # airless altitude of the centre (degrees) at the transits
    alt_before: np.ndarray
    alt_after: np.ndarray
    level: np.ndarray                  # the centre's altitude when the upper limb touches the horizon (per day)
    dec_noon: np.ndarray               # the Sun's declination at noon (degrees): no Asr where |lat − dec| ≥ 90°
    ev: dict = field(default_factory=dict)   # event name -> TT array


def _anchor(tt: float, lat: float) -> float:
    """TT JD of the summer solstice (of the hemisphere of `lat`) nearest to `tt`: the centre of the season."""
    base = JUNE_SOLSTICE_2000 + (0.0 if lat >= 0 else TROPICAL_YEAR / 2)
    return base + round((tt - base) / TROPICAL_YEAR) * TROPICAL_YEAR


def _roots(f, a: np.ndarray, b: np.ndarray, level: np.ndarray) -> np.ndarray:
    """The root of f(tt) = level in each piece [a, b] (f monotonic there) to TOL_DAYS; NaN where the two ends lie
    on the same side. `f` returns (value, rate per day): Newton steps, kept inside the shrinking bracket (else the
    bracket's middle), so it converges in a few vectorised calls and cannot leave the piece."""
    fa, _ = f(a)
    fb, _ = f(b)
    fa, fb = fa - level, fb - level
    ok = (fa > 0) != (fb > 0)
    lo, hi = a.copy(), b.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(ok, a - fa * (b - a) / (fb - fa), (a + b) / 2)          # first guess: the chord
        for _ in range(60):
            fx, dx = f(x)
            fx = fx - level
            same = (fx > 0) == (fa > 0)
            lo, hi = np.where(same, x, lo), np.where(same, hi, x)
            step = fx / dx
            nx = x - step
            # inclusive bounds: at the root x is itself a bracket end, and its Newton step must still count
            nx = np.where(np.isfinite(nx) & (nx >= lo) & (nx <= hi), nx, (lo + hi) / 2)
            done = (np.abs(step) < TOL_DAYS) | ~ok
            x = nx
            if done.all():
                break
    x[~ok] = np.nan
    return x


DEG_PER_DAY = 360.0                    # the Sun's hour angle grows by one turn a (solar) day


class _Sun:
    """The Sun seen from one observer, evaluated for arrays of TT JD: altitude, its rate and the hour angle."""

    def __init__(self, bodies, obs: Observer):
        earth, self.sun, _ = bodies
        self.v = obs.vantage(earth)
        self.obs = obs
        self.cos_lat = math.cos(math.radians(obs.lat))

    def app(self, x):
        tm = ts.tt_jd(x)
        tm._nutation_angles_radians = iau2000b_radians(tm)   # a mas of difference: far below the 1 ms roots
        return self.v.at(tm).observe(self.sun).apparent()

    def alt(self, x):
        """(airless altitude, its rate) in degrees and degrees per day: d(alt)/dt = −cosφ cosδ sinH / cos(alt)."""
        a = self.app(x)
        alt = a.altaz()[0].degrees
        ha, dec, _ = a.hadec()
        rate = (-self.cos_lat * np.cos(dec.radians) * np.sin(ha.radians) / np.cos(np.radians(alt))
                * DEG_PER_DAY)
        return alt, rate

    def refracted(self, x):
        """(altitude seen through the air, its rate): Asr's shadow is cast by the refracted Sun."""
        alt, rate = self.alt(x)
        return S.refract_deg(alt, self.obs.temperature_c, self.obs.pressure_hpa), rate

    def transit(self, guess: np.ndarray, upper: bool) -> np.ndarray:
        """The meridian transits nearest the guesses (upper: hour angle 0, lower: 12 h), by Newton steps on the
        hour angle (it grows almost uniformly, so four steps reach microseconds)."""
        t = np.asarray(guess, dtype=float).copy()
        for _ in range(4):
            ha = self.app(t).hadec()[0].degrees - (0.0 if upper else 180.0)
            t = t - ((ha + 180.0) % 360.0 - 180.0) / DEG_PER_DAY
        return t


def _scan(bodies, obs: Observer, guess: np.ndarray, fajr: float, isha: float, with_asr: bool) -> Scan:
    """The solar days whose noon is nearest each of `guess` (TT JD) at `obs`: transits, then the roots of each
    event in its half-day piece (see `Scan`). `with_asr` adds Asr I / II (the reference places of rule B)."""
    sun = _Sun(bodies, obs)
    noon = sun.transit(guess, True)
    before, after = sun.transit(noon - 0.5, False), sun.transit(noon + 0.5, False)
    at_noon = sun.app(noon)
    alt_noon = at_noon.altaz()[0].degrees
    sd = np.degrees(np.arcsin(S.SUN_RADIUS_KM / at_noon.distance().km))
    level = obs.horizon_deg - sd
    dec_noon = at_noon.radec(epoch="date")[1].degrees
    out = Scan(noon, before, after, alt_noon, sun.alt(before)[0], sun.alt(after)[0], level, dec_noon)
    out.ev["Sunrise"] = _roots(sun.alt, before, noon, level)
    out.ev["Maghrib"] = _roots(sun.alt, noon, after, level)
    out.ev["Fajr"] = _roots(sun.alt, before, noon, np.full(len(noon), -fajr))
    out.ev["Isha"] = _roots(sun.alt, noon, after, np.full(len(noon), -isha))
    out.ev["Dhuhr"] = noon.copy()
    if with_asr:
        # the noon shadow from the refracted noon Sun, as `prayer.asr_altitude` with the air
        noon_alt = S.refract_deg(90.0 - np.abs(obs.lat - dec_noon), obs.temperature_c, obs.pressure_hpa)
        noon_shadow = 1.0 / np.tan(np.radians(noon_alt))
        for name, factor in (("Asr I", 1.0), ("Asr II", 2.0)):
            target = np.degrees(np.arctan(1.0 / (factor + noon_shadow)))
            out.ev[name] = _roots(sun.refracted, noon, after, target)
    return out


def _noon_guesses(lo: float, hi: float, lon: float) -> np.ndarray:
    """One rough local noon (TT JD) per day in [lo, hi]: 12:00 UT shifted by the longitude (the transit search
    corrects the equation of time and ΔT)."""
    days = np.arange(math.floor(lo), math.ceil(hi) + 1, dtype=float)
    return days - (lon / 360.0)              # JD days start at 12:00 UT


def _reference(bodies, place: Observer, noon: np.ndarray, idx: np.ndarray, fajr: float, isha: float,
               lon: float) -> dict:
    """Events of a reference place (45° or Makkah) for the local solar days `idx`, as full-length arrays by event
    name (NaN on the other days): each the reference event's TT JD minus its own noon, plus the local noon, so
    the reference intervals from Dhuhr are carried over. `lon` is the local longitude (the reference day is the
    one whose noon is nearest)."""
    n = len(noon)
    out = {e: np.full(n, np.nan) for e in EVENTS}
    if len(idx):
        ref = _scan(bodies, place, noon[idx] + (lon - place.lon) / 360.0, fajr, isha, with_asr=True)
        for e in EVENTS:
            out[e][idx] = noon[idx] + (ref.ev[e] - ref.noon)
    return out


def _ramp(real: np.ndarray, valid: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The paper's ramp (step 3) on times as offsets from noon (days): from the last valid day, 5 minutes a day
    toward the estimate `target`, until within 5 minutes of it; the same backward from the first valid day after a
    run. Where both ramps reach a day, the one nearer the estimate wins. NaN in `target`: no estimate (no night)."""
    step, n = STEP_MIN / 1440.0, len(target)

    def walk(order):
        """One ramp, over the day indices in `order` (forward or backward): offsets from noon in days for the days
        the ramp reaches, NaN elsewhere (valid days, days without an estimate, days past the meeting point)."""
        out = np.full(n, np.nan)
        last = None
        for k in order:
            if valid[k]:
                last = real[k]
            elif last is None or not np.isfinite(target[k]):
                last = None
            else:
                d = target[k] - last
                last = last + math.copysign(step, d)
                if abs(target[k] - last) <= step or (target[k] - last) * d < 0:
                    last = None                        # reached the estimate: no more ramp in this run
                else:
                    out[k] = last
        return out

    fwd, bwd = walk(range(n)), walk(range(n - 1, -1, -1))
    out = target.copy()
    for k in range(n):
        c = [x for x in (fwd[k], bwd[k]) if np.isfinite(x)]
        if c and np.isfinite(target[k]):
            out[k] = min(c, key=lambda x: abs(x - target[k]))
    return out


def _carry(real: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """For each day, the offset of the nearest valid day in time, before or after it (the day before on a tie):
    the "nearest day" rules. Through a long polar spell the source switches once, at its middle."""
    n = len(real)
    out = np.full(n, np.nan)
    idx = np.flatnonzero(valid)
    if not len(idx):
        return out
    pos = np.searchsorted(idx, np.arange(n))                # first valid day at or after each day
    after = idx[np.minimum(pos, len(idx) - 1)]
    before = idx[np.maximum(pos - 1, 0)]
    k = np.arange(n)
    use_after = (np.abs(after - k) < np.abs(k - before)) | (before > k)
    src = np.where(use_after, after, before)
    out[:] = real[src]
    return out


@dataclass
class Season:
    """The estimated events of every solar day of a season (`local.noon` indexes them), with the averages used.

    `time[name][k]` is the TT JD to use where `key[name][k]` names a rule ("" keeps the real time); `share_*` are
    the local relative averages (None when the place has no day with the sign)."""
    local: Scan
    time: dict
    key: dict
    share_fajr: float | None
    share_isha: float | None
    window: tuple                      # (first, last) TT JD of the days averaged


def _share(num: np.ndarray, night: np.ndarray, ok: np.ndarray, noon: np.ndarray, lo: float, hi: float):
    """Mean of num / night over the valid days with noon in [lo, hi]; None when there is none."""
    m = ok & np.isfinite(num) & np.isfinite(night) & (night > 0) & (noon >= lo) & (noon <= hi)
    return float(np.mean(num[m] / night[m])) if m.any() else None


def _build(bodies, obs: Observer, fajr: float, isha: float, rule: HighLatRule, anchor: float) -> Season:
    """The season around `anchor` (see `Season`)."""
    half = SCAN_HALF if rule.polar == "nearest_day" else SEASON_HALF + 8   # nearest day may reach far for a value
    # nearest day carries Asr over from the last day that had one: only that rule needs this place's own Asr
    loc = _scan(bodies, obs, _noon_guesses(anchor - half, anchor + half, obs.lon), fajr, isha,
                with_asr=rule.polar == "nearest_day")
    E, noon = loc.ev, loc.noon
    n = len(noon)
    rise, sset = E["Sunrise"], E["Maghrib"]
    nan = np.full(n, np.nan)
    night_after = np.concatenate([rise[1:], [np.nan]]) - sset         # sunset of day k to sunrise of day k + 1
    night_before = rise - np.concatenate([[np.nan], sset[:-1]])       # sunset of day k − 1 to sunrise of day k
    time = {e: nan.copy() for e in EVENTS}
    key = {e: np.array([""] * n, dtype=object) for e in EVENTS}

    def valid_of(name):
        """(offset from noon, real and not disturbed) of a real Fajr or Isha."""
        off = E[name] - noon
        ok = np.isfinite(off)
        if rule.disturbed:
            jump = DISTURBED_MIN / 1440.0
            prev = np.concatenate([[np.nan], off[:-1]])
            nxt = np.concatenate([off[1:], [np.nan]])
            with np.errstate(invalid="ignore"):
                bad = (np.abs(off - prev) > jump) | (np.abs(off - nxt) > jump)   # NaN neighbours compare False
            ok = ok & ~bad
        return off, ok

    off_i, ok_i = valid_of("Isha")
    off_f, ok_f = valid_of("Fajr")
    window = (anchor - SEASON_HALF, anchor + SEASON_HALF)
    sh_i = _share(E["Isha"] - sset, night_after, ok_i, noon, *window)
    sh_f = _share(rise - E["Fajr"], night_before, ok_f, noon, *window)

    # the reference places, only on the days that may use them
    polar_days = (~np.isfinite(rise) | ~np.isfinite(sset) | ~np.isfinite(night_after) | ~np.isfinite(night_before)
                  | (np.abs(obs.lat - loc.dec_noon) >= 90.0))
    everyday = rule.polar_scope == "all" and abs(obs.lat) >= POLAR_LAT and rule.polar in ("as_45", "makkah")
    want = np.zeros(n, bool)
    if rule.polar in ("as_45", "makkah"):
        want |= np.ones(n, bool) if everyday else polar_days
    ref45 = None
    if rule.polar == "as_45":
        o45 = Observer(math.copysign(REF_LAT, obs.lat), obs.lon, 0.0, 0.0, False, obs.temperature_c, obs.pressure_hpa)
        ref45 = _reference(bodies, o45, noon, np.flatnonzero(want), fajr, isha, obs.lon)
    mak = None
    if rule.polar == "makkah":
        om = Observer(*MAKKAH, 0.0, 0.0, False, obs.temperature_c, obs.pressure_hpa)
        mak = _reference(bodies, om, noon, np.flatnonzero(want), fajr, isha, obs.lon)

    # ---- rule A: Fajr and Isha without a twilight sign ---------------------------------------------------
    tw = rule.twilight
    if tw == "local_relative" and (sh_i is None or sh_f is None):
        tw = "seventh"                   # no day with the sign at all: the share cannot be found; 1/7 instead
    for name, off, ok, night, edge, sign in (("Isha", off_i, ok_i, night_after, sset, 1.0),
                                             ("Fajr", off_f, ok_f, night_before, rise, -1.0)):
        share = {"local_relative": sh_i if name == "Isha" else sh_f, "seventh": 1 / 7, "middle": 0.5}.get(tw)
        if tw == "nearest_day":
            t_off = np.where(np.isfinite(night), _carry(off, ok), np.nan)
        elif share is not None:
            t_off = edge + sign * share * night - noon
        else:
            t_off = nan.copy()
        if rule.ramp and tw in RAMPED:
            t_off = _ramp(off, ok, t_off)
        use = ~ok & np.isfinite(t_off)
        time[name][use] = noon[use] + t_off[use]
        key[name][use] = tw

    # ---- rule B: no sunrise or no sunset ----------------------------------------------------------------
    if rule.polar != "off":
        src = ref45 if rule.polar == "as_45" else mak
        polar_key = "nearest_day_polar" if rule.polar == "nearest_day" else rule.polar
        for name in EVENTS:
            if name == "Dhuhr":
                continue                 # the transit always occurs
            real = E.get(name)
            if everyday:
                missing = np.ones(n, bool)
            elif name == "Isha":         # no night after this day's noon: rule A has nothing to take a share of
                missing = ~ok_i & ~np.isfinite(night_after)
            elif name == "Fajr":
                missing = ~ok_f & ~np.isfinite(night_before)
            elif name.startswith("Asr"):  # no shadow where the Sun's centre stays down at noon
                missing = np.abs(obs.lat - loc.dec_noon) >= 90.0             # as `prayer.compute_prayers`
                if real is not None:
                    real = np.where(missing, np.nan, real)                   # a root on such a day is no Asr
            else:                        # sunrise, sunset
                missing = ~np.isfinite(real)
            if not missing.any():
                continue
            if src is not None:
                value = src[name]
            elif name in ("Fajr", "Isha"):   # nearest day: the nearest day with a night, its Fajr / Isha as used
                have = np.where(key[name] != "", time[name], np.where(ok_f if name == "Fajr" else ok_i, real, nan))
                value = noon + _carry(have - noon, np.isfinite(have))
            else:                        # nearest day: the nearest day this event occurred, same interval from noon
                value = noon + _carry(real - noon, np.isfinite(real))
            use = missing & np.isfinite(value)
            time[name][use] = value[use]
            key[name][use] = polar_key
        if src is not None:
            # A real Fajr / Isha with an estimated sunrise / sunset beside it: the estimate keeps the reference
            # place's gap from the real event, not its clock time (at Alta on 13 Dec, 15°: Fajr 06:43 real, the
            # 45°N sunrise 06:56 would leave 13 minutes; the 45°N gap of 1 h 29 m gives 08:12)
            for edge, sign_name, sign in (("Sunrise", "Fajr", 1.0), ("Maghrib", "Isha", -1.0)):
                real_sign = E.get(sign_name)
                if real_sign is None:
                    continue
                gap = src[edge] - src[sign_name]
                with np.errstate(invalid="ignore"):
                    move = ((key[edge] == polar_key) & (key[sign_name] == "") & np.isfinite(real_sign)
                            & np.isfinite(gap) & (sign * gap > 0))
                value = real_sign + gap
                value = np.where(sign > 0, np.minimum(value, noon), np.maximum(value, noon))   # never past Dhuhr
                time[edge][move] = value[move]

    # keep the order: Isha not before Maghrib, Fajr not after sunrise (mixed real and estimated events)
    final = {e: np.where(key[e] != "", time[e], E.get(e, nan)) for e in EVENTS}
    with np.errstate(invalid="ignore"):
        late = (key["Isha"] != "") & (final["Isha"] < final["Maghrib"])
        early = (key["Fajr"] != "") & (final["Fajr"] > final["Sunrise"])
    time["Isha"][late] = final["Maghrib"][late]
    time["Fajr"][early] = final["Sunrise"][early]
    for name in ("Asr I", "Asr II"):     # an estimated Asr stays before Maghrib (its day may differ from Maghrib's)
        with np.errstate(invalid="ignore"):
            past = (key[name] != "") & (time[name] > final["Maghrib"])
        time[name][past] = final["Maghrib"][past]
    return Season(loc, time, key, sh_f, sh_i, window)


_CACHE: dict = {}
_CACHE_MAX = 12


def season(bodies, obs: Observer, fajr: float, isha: float, rule: HighLatRule, noon_tt: float) -> Season | None:
    """The cached `Season` holding the solar day of `noon_tt`, or None where the rule is off or the place never
    loses a sign at these angles (nothing to estimate). With `bodies` None, only a season already computed is
    returned (for notes written after the calculation)."""
    if rule is None or rule.off or not can_lose_signs(obs.lat, fajr, isha):
        return None
    anchor = _anchor(noon_tt, obs.lat)
    # Not keyed by `bodies`: the ephemeris manager builds new vector objects on every call, and the JPL files it
    # chooses between agree far below the 1 ms of these times.
    k = (obs, float(fajr), float(isha), rule, round(anchor, 3))
    s = _CACHE.get(k)
    if s is None and bodies is not None:
        s = _build(bodies, obs, fajr, isha, rule, anchor)
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[k] = s
    return s


# ------------------------------------------------------------------------------------------------ one day
class Resolved(NamedTuple):
    """One event of one day after the rules: its time (TT JD, None if it does not occur), the rule that estimated it
    (None: the real time) and, when it does not occur, why (an `absent_label` key)."""
    tt: float | None
    estimated: str | None
    absent: str | None


def _why(name: str, alt_before: float, alt_noon: float, alt_after: float, level: float, fajr: float,
         isha: float) -> str:
    """Why event `name` does not occur on a day with these transit altitudes (airless, degrees): a key of
    `ABSENT` (see `absent_label`). `level` is the centre's altitude at sunrise or sunset."""
    if name == "Sunrise":
        return "doesnt_rise" if alt_noon <= level else "up_all_day" if alt_before > level else "no_sunrise_today"
    if name == "Maghrib":
        return "down_all_day" if alt_noon <= level else "doesnt_set" if alt_after > level else "no_sunset_today"
    if name in ("Fajr", "Isha"):
        low = alt_before if name == "Fajr" else alt_after
        angle = fajr if name == "Fajr" else isha
        if low > level:
            return "sun_up_all_night"
        if low > -angle:
            return "twilight_all_night"
        return "no_twilight" if alt_noon < -angle else "not_today"
    if name.startswith("Asr"):
        return "sun_too_low" if alt_noon <= max(level, 0.0) else "not_today"
    return "not_today"


def day_altitudes(bodies, obs: Observer, noon_tt: float) -> tuple[float, float, float, float]:
    """(altitude half a day before noon, at noon, half a day after, horizon level) in degrees, airless: enough to
    say why an event is missing (the lowest point is flat, so ± half a day stands in for the lower transits)."""
    earth, sun, _ = bodies
    app = obs.vantage(earth).at(ts.tt_jd(np.array([noon_tt - 0.5, noon_tt, noon_tt + 0.5]))).observe(sun).apparent()
    alt = app.altaz()[0].degrees
    sd = math.degrees(math.asin(S.SUN_RADIUS_KM / float(app.distance().km[1])))
    return float(alt[0]), float(alt[1]), float(alt[2]), obs.horizon_deg - sd


def _day(s: Season | None, noon_tt: float) -> int | None:
    """Index of the solar day of `noon_tt` in season `s` (None if it is not there)."""
    if s is None or not len(s.local.noon):
        return None
    k = int(np.argmin(np.abs(s.local.noon - noon_tt)))
    return k if abs(s.local.noon[k] - noon_tt) < 0.05 else None


def resolve(bodies, obs: Observer, fajr: float, isha: float, rule: HighLatRule | None, noon_tt: float | None,
            raw: dict) -> dict:
    """The seven events of one local day after the rules: name -> `Resolved`.

    `raw` maps each name to the real time found by the day's own searches (TT JD or None); `noon_tt` is the day's
    Dhuhr. A real time stays as found; a missing (or disturbed) Fajr / Isha and the events of a polar day are
    taken from the season. Where nothing estimates a missing event, `absent` says why it does not occur."""
    out = {n: Resolved(raw.get(n), None, None) for n in EVENTS}
    if noon_tt is None:
        return {n: Resolved(t, None, None if t is not None else "not_today") for n, (t, _e, _a) in out.items()}
    s = season(bodies, obs, fajr, isha, rule, noon_tt) if rule is not None else None
    k = _day(s, noon_tt)
    alts = None
    if k is not None:
        loc = s.local
        alts = (float(loc.alt_before[k]), float(loc.alt_noon[k]), float(loc.alt_after[k]), float(loc.level[k]))
        for n in EVENTS:
            if s.key[n][k]:
                out[n] = Resolved(float(s.time[n][k]), s.key[n][k], None)
            elif raw.get(n) is None and n in loc.ev and np.isfinite(loc.ev[n][k]):
                out[n] = Resolved(float(loc.ev[n][k]), None, None)   # real, missed by a sampled search
    for n, r in out.items():
        if r.tt is None:
            if alts is None:
                alts = day_altitudes(bodies, obs, noon_tt)
            out[n] = Resolved(None, None, _why(n, *alts, fajr, isha))
    return out


def morning(bodies, obs: Observer, fajr: float, isha: float, rule: HighLatRule | None, noon_tt: float,
            sunrise: float | None, fajr_tt: float | None) -> tuple[Resolved, Resolved]:
    """(sunrise, Fajr) of the solar day of `noon_tt` after the rules, from the real times found (TT JD or None):
    the countdown to tomorrow's Fajr uses it. Cheap once the season is cached."""
    s = season(bodies, obs, fajr, isha, rule, noon_tt) if rule is not None else None
    k = _day(s, noon_tt)
    out = []
    for name, real in (("Sunrise", sunrise), ("Fajr", fajr_tt)):
        if k is not None and s.key[name][k]:
            out.append(Resolved(float(s.time[name][k]), s.key[name][k], None))
        else:
            out.append(Resolved(real, None, None))
    return out[0], out[1]


# --------------------------------------------------------------------------------------------- previews
class Preview(NamedTuple):
    """One example day for comparing the options: its solar noon (TT JD) and, for each option of the rule being chosen,
    the `Resolved` events that day (name -> Resolved)."""
    noon_tt: float
    rows: dict


def preview(bodies, obs: Observer, fajr: float, isha: float, base: HighLatRule, kind: str,
            noon_tt: float) -> Preview | None:
    """What each option of one rule does on a day that needs it: `kind` "twilight" (Fajr / Isha without a sign, on a
    day with a sunrise and sunset) or "polar" (a day without sunrise or sunset), the other settings as in `base`.

    The day is the one of `noon_tt` (TT JD) when it needs the rule, else the nearest such day of its season; None
    where the place has no such day (the rule is not needed here). The first call at a place builds seasons (about
    a second each), so it is best run in the background."""
    if not can_lose_signs(obs.lat, fajr, isha):
        return None
    # the real events do not depend on the rule: any rule that builds a season finds them
    probe = replace(base, twilight="local_relative") if base.twilight == "off" else base
    probe = replace(probe, polar="as_45") if probe.polar == "off" else probe
    sea = season(bodies, obs, fajr, isha, probe, noon_tt)
    if sea is None:
        return None
    ev, noon = sea.local.ev, sea.local.noon
    day = np.isfinite(ev["Sunrise"]) & np.isfinite(ev["Maghrib"])
    if kind == "twilight":
        need = day & (~np.isfinite(ev["Fajr"]) | ~np.isfinite(ev["Isha"]))
    else:
        need = ~day
    ks = np.flatnonzero(need)
    if not len(ks):
        return None
    k = int(ks[np.argmin(np.abs(noon[ks] - noon_tt))])
    raw = {n: (float(a[k]) if np.isfinite(a[k]) else None) for n, a in ev.items()}
    rows = {}
    for key in (TWILIGHT_RULES if kind == "twilight" else POLAR_RULES):
        rule = (replace(base, twilight=key, polar="off") if kind == "twilight" else
                replace(base, polar=key, polar_scope="days"))
        rows[key] = resolve(bodies, obs, fajr, isha, rule, float(noon[k]), raw)
    return Preview(float(noon[k]), rows)


# --------------------------------------------------------------------------------------------- the wording
ABSENT = {                             # key -> (short text in place of a time, helper sentence)
    "up_all_day": ("Up all day", "The Sun does not set or rise: it is up all day"),
    "doesnt_set": ("Doesn't set", "The Sun stays above the horizon through the night"),
    "doesnt_rise": ("Doesn't rise", "The Sun stays below the horizon all day"),
    "down_all_day": ("Down all day", "The Sun stays below the horizon all day"),
    "no_sunrise_today": ("No sunrise today", "The Sun rises just after this local day"),
    "no_sunset_today": ("No sunset today", "The Sun sets just after this local day"),
    "sun_up_all_night": ("Sun up all night", "The Sun does not set, so there is no night"),
    "twilight_all_night": ("Twilight all night", "The Sun never gets down to the angle: twilight lasts all night"),
    "no_twilight": ("No twilight", "The Sun stays too far below the horizon for twilight"),
    "sun_too_low": ("Sun too low", "The Sun does not rise far enough to cast the Asr shadow"),
    "not_today": ("Not today", "This event falls outside this local day"),
}
ESTIMATED = {                          # rule key -> short name of the estimate
    "local_relative": "Local relative",
    "nearest_day": "Nearest day",
    "seventh": "One-seventh of night",
    "middle": "Middle of night",
    "as_45": "As at 45°",
    "makkah": "Makkah intervals",
    "nearest_day_polar": "Nearest day",
}


def absent_label(key: str | None) -> tuple[str, str]:
    """(short text, helper sentence) for an event that does not occur, by its `Resolved.absent` key."""
    return ABSENT.get(key or "not_today", ABSENT["not_today"])


def estimate_label(key: str | None, name: str = "", lat: float = 0.0) -> str:
    """The short name of the rule that estimated an event: "Local relative", "As at 45°N" ..."""
    if key == "as_45":
        return f"As at 45°{'N' if lat >= 0 else 'S'}"
    return ESTIMATED.get(key or "", "Estimated")


SOURCES = {                            # rule key -> where the rule comes from (export notes, the verification log)
    "local_relative": "local relative estimation, Odeh 2009, adopted by the MWL Fiqh Council",
    "nearest_day": "MWL Fiqh Council 1982: the times of the nearest day with the sign",
    "seventh": "one-seventh of the night",
    "middle": "the middle of the night",
    "as_45": "MWL Fiqh Council 1986, Resolution 6; ECFR Resolution 2/12",
    "makkah": "Makkah's intervals from Dhuhr",
    "nearest_day_polar": "the times of the nearest day the event occurred",
}


def short_label(key: str, polar: bool = False) -> str:
    """A rule's name without its source, for short labels:
    "Local relative", "As at 45°", "One-seventh"."""
    if not polar and key in SHORT_TWILIGHT:
        return SHORT_TWILIGHT[key]
    return (POLAR_RULES if polar else TWILIGHT_RULES)[key].split(" (")[0]


SHORT_TWILIGHT = {"seventh": "One-seventh", "middle": "Middle of night"}


def rule_name(key: str | None) -> str:
    """Where the rule of an estimated event comes from (see SOURCES)."""
    return SOURCES.get(key or "", "estimated")
