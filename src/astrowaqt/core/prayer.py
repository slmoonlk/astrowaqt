"""Prayer times from discrete altitude searches.

The rules, for one local day [t0, t1):

* Sunrise / Maghrib: the Sun's upper limb on the observer's horizon (refraction + dip + terrestrial refraction), see
  :func:`sun.rise_set`: the sunrise before the day's noon and the sunset after it. Where the Sun sets after local
  midnight (Reykjavik in June) the Maghrib of a day carries the next date; the sunset just after the day's own first
  midnight belongs to the evening before.
* Dhuhr: the Sun's upper meridian transit (no added minutes). On a Friday it is shown as Jummah
  (:func:`shown_name`); the event keeps the name "Dhuhr" in the code and in saved options.
* Fajr / Isha: the Sun's centre at −`fajr_angle` / −`isha_angle` degrees (airless), the last upward crossing
  before noon and the first downward crossing after it. The windows reach half a day outside the local day, so
  a Fajr before local midnight (high latitudes in summer) is still found.
* Isha as an interval (`isha_interval_min` > 0): Maghrib plus that many minutes, in place of the angle.
* Precaution (`precaution_min`): minutes added to named events after the rules above (see :mod:`methods`).
* Asr I / Asr II: the shadow equals 1× / 2× the object's length plus the noon shadow. Both shadows are cast by the
  Sun as seen through the air: the noon shadow from the refracted noon altitude, and the Asr condition tested against
  the refracted altitude (see :func:`asr_altitude`).
* High latitudes (`highlat`): where Fajr / Isha have no twilight sign, or the Sun does not rise or set, the times
  are estimated by the chosen rule (:mod:`highlat`); such an event carries the rule in `estimated`, and an event
  that still does not occur carries the reason in `absent`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import highlat as H
from . import sun as S
from .events import crossings
from .observer import Observer
from .timescale import CivilDate, day_bounds, ts, weekday


@dataclass(frozen=True)
class PrayerEvent:
    """One event of the day; `time` is None (and alt / az too) when it does not occur, e.g. polar day."""
    name: str
    time: object | None        # Skyfield Time or None (does not occur)
    alt: float | None = None
    az: float | None = None
    estimated: str | None = None   # the high-latitude rule that estimated it (a `highlat` key); None: real
    absent: str | None = None      # why it does not occur (a `highlat.ABSENT` key); None when it occurs


# Asr I: shadow = 1 × length + noon shadow (the majority rule: Shafiʿi, Maliki, Hanbali).
# Asr II: shadow = 2 × length + noon shadow (Hanafi). Shown by number, without school names.
ASR_SHAFII = "Asr I"
ASR_HANAFI = "Asr II"
NAMES = ("Fajr", "Sunrise", "Dhuhr", ASR_SHAFII, ASR_HANAFI, "Maghrib", "Isha")
ASR_FACTOR = {ASR_SHAFII: 1, ASR_HANAFI: 2}
# Names used before "Asr I / Asr II", still accepted in saved options
LEGACY_NAMES = {"Asr (Shafiʿi)": ASR_SHAFII, "Asr (Hanafi)": ASR_HANAFI}


# Cached: callers may ask many times a second, and `weekday` builds a Skyfield Time.
@lru_cache(maxsize=512)
def noon_name(year: int, month: int, day: int) -> str:
    """What Dhuhr is called on this local calendar date: "Jummah" on a Friday, else "Dhuhr"."""
    return "Jummah" if weekday(year, month, day) == 4 else "Dhuhr"


def shown_name(name: str, date) -> str:
    """The name to show for event `name` on local `date` (anything with year, month, day): only Dhuhr changes."""
    return noon_name(date.year, date.month, date.day) if name == "Dhuhr" else name


def current_names(names) -> list[str]:
    """Translate saved prayer names to the current ones (unknown names are dropped)."""
    out = [LEGACY_NAMES.get(n, n) for n in names]
    return [n for n in out if n in NAMES]


def _events(bodies, obs: Observer, named: list[tuple[str, object | None]], estimated: dict | None = None,
            absent: dict | None = None) -> list[PrayerEvent]:
    """PrayerEvents with the Sun's altitude and azimuth at each time, computed in one vectorised call;
    `estimated` / `absent` map names to their high-latitude rule / reason."""
    estimated, absent = estimated or {}, absent or {}
    found = [t for _n, t in named if t is not None]
    if found:
        # Rebuild the times as one array Time from their two-part TT (whole day + fraction): no precision is lost.
        both = ts.tt_jd(np.array([float(t.whole) for t in found]), np.array([float(t.tt_fraction) for t in found]))
        earth, sun, _ = bodies
        alt, az, _d = obs.vantage(earth).at(both).observe(sun).apparent().altaz()
        alts, azs = alt.degrees, az.degrees
    out, i = [], 0
    for name, t in named:
        if t is None:
            out.append(PrayerEvent(name, None, absent=absent.get(name)))
        else:
            out.append(PrayerEvent(name, t, float(alts[i]), float(azs[i]), estimated.get(name)))
            i += 1
    return out


def noon_shadow(lat: float, dec: float, temperature_c: float | None = None, pressure_hpa: float | None = None) -> float:
    """A vertical object's shadow at noon, in object lengths: cot of the Sun's noon altitude 90° − |φ − δ| (φ latitude,
    δ the Sun's declination at noon, degrees). With `temperature_c` and `pressure_hpa` the altitude is the refracted
    one, as a real shadow is cast by the Sun seen through the air (in a London winter the noon Sun is 15° up and
    refraction, 3.5', shortens the shadow enough to move Asr by half a minute); without them, the geometric
    tan|φ − δ|. Only defined while the Sun is up at noon (|φ − δ| < 90°)."""
    alt = 90.0 - abs(lat - dec)
    if temperature_c is not None and pressure_hpa is not None:
        alt = float(S.refract_deg(alt, temperature_c, pressure_hpa))
    return 1.0 / math.tan(math.radians(alt))


def asr_altitude(lat: float, dec: float, factor: float, temperature_c: float | None = None,
                 pressure_hpa: float | None = None) -> float:
    """Sun altitude (degrees) at which a vertical object's shadow is `factor` × its length plus the noon shadow:
    cot(altitude) = factor + noon shadow (see :func:`noon_shadow`). With `temperature_c` and `pressure_hpa` the noon
    shadow is the refracted one and the result is a refracted (seen) altitude, to be compared with the refracted Sun;
    without them, both are geometric.
    """
    return math.degrees(math.atan(1.0 / (factor + noon_shadow(lat, dec, temperature_c, pressure_hpa))))


# Half a solar day, with a margin for the lower transit, which is not exactly half a day from noon (days). No rise or
# set of another solar day can fall in the margin: past the lower transit the Sun climbs again, and before it, sinks.
HALF_DAY = 0.501


def with_extras(times: dict, estimated: dict, absent: dict, isha_interval_min: float = 0.0,
                precaution_min: dict | None = None) -> dict:
    """The times that the options move after the Sun's rules: name -> new TT Julian Date (None: does not occur).

    `times` maps every event name to its TT Julian Date or None. Isha as an interval is counted from Maghrib before
    Maghrib's own precaution minutes, and takes Maghrib's high-latitude rule or reason: `estimated` and `absent`
    (name -> key) are updated in place. Shared by the single day and the date ranges, so both give the same times."""
    out = {}
    if isha_interval_min > 0:
        sunset = times["Maghrib"]
        out["Isha"] = sunset + isha_interval_min / 1440.0 if sunset is not None else None
        for marks in (estimated, absent):
            marks.pop("Isha", None)
            if marks.get("Maghrib"):
                marks["Isha"] = marks["Maghrib"]
    for name, minutes in (precaution_min or {}).items():
        t = out.get(name, times.get(name))
        if t is not None and minutes:
            out[name] = t + minutes / 1440.0
    return out


def compute_prayers(bodies, obs: Observer, civil: CivilDate, utc_offset_hours: float,
                    fajr_angle: float = 15.0, isha_angle: float = 15.0, isha_interval_min: float = 0.0,
                    precaution_min: dict | None = None, highlat: H.HighLatRule | None = None) -> list[PrayerEvent]:
    """All seven events (in :data:`NAMES` order) for the local calendar day of `civil` at the given UTC offset.

    `highlat` estimates what the Sun's signs do not give (see :mod:`highlat`); None keeps only real times (and
    still says why a missing event does not occur).
    `isha_interval_min` > 0 puts Isha that many minutes after Maghrib (None when Maghrib does not occur).
    `precaution_min` maps event names to minutes added to them (an event that does not occur stays None).
    """
    t0, t1 = day_bounds(civil, utc_offset_hours)
    alt_fn = S.sun_alt_fn(bodies, obs)

    noons = S.transits(bodies, obs, t0, t1)
    noon = noons[0] if noons else None

    fajr = isha = sunrise = sunset = None
    asr: dict[float, object | None] = {1.0: None, 2.0: None}
    # Without a transit (cannot happen on Earth, but the search could miss it) the other searches have no anchor.
    if noon is not None:
        # Sunrise and Maghrib around this noon, not in the clock's day: the sunset may come after local midnight
        rises, sets = S.rise_set(bodies, obs, ts.tt_jd(noon.tt - HALF_DAY), ts.tt_jd(noon.tt + HALF_DAY))
        rises, sets = [t for t in rises if t.tt < noon.tt], [t for t in sets if t.tt > noon.tt]
        sunrise, sunset = rises[-1] if rises else None, sets[0] if sets else None
        # Fajr: the LAST upward crossing of −fajr_angle before noon, searched from half a day before midnight
        t_prev = ts.tt_jd(t0.tt - 0.5)
        times, up = crossings(alt_fn, t_prev, noon, -fajr_angle)
        ups = [times[i] for i in range(len(times)) if up[i]]
        fajr = ups[-1] if ups else None
        # Isha: the FIRST downward crossing of −isha_angle after noon, up to half a day after the next midnight
        t_next = ts.tt_jd(t1.tt + 0.5)
        times, up = crossings(alt_fn, noon, t_next, -isha_angle)
        downs = [times[i] for i in range(len(times)) if not up[i]]
        isha = downs[0] if downs else None
        dec = S.sun_dec_deg(bodies, obs, noon)
        # A real shadow is cast by the Sun as seen through the atmosphere, so both shadows use the refracted Sun: the
        # noon shadow in the target (`asr_altitude` with the air) and the Asr condition on the refracted altitude.
        asr_alt_fn = S.sun_alt_fn(bodies, obs, refracted=True)
        # |φ − δ| ≥ 90°: the Sun stays below the horizon at noon (polar night), it casts no shadow and has no Asr
        for factor in (asr if abs(obs.lat - dec) < 90.0 else ()):
            target = asr_altitude(obs.lat, dec, factor, obs.temperature_c, obs.pressure_hpa)
            times, up = crossings(asr_alt_fn, noon, t1, target, step_days=1 / 288)
            downs = [times[i] for i in range(len(times)) if not up[i]]
            asr[factor] = downs[0] if downs else None

    times = [fajr, sunrise, noon, asr[1.0], asr[2.0], sunset, isha]
    estimated, absent = {}, {}
    # A missing event, or (where signs can fail) a disturbed Fajr / Isha or the polar scope "every day": the rules
    if None in times or (highlat is not None and H.can_lose_signs(obs.lat, fajr_angle, isha_angle)):
        raw = {n: (float(t.tt) if t is not None else None) for n, t in zip(NAMES, times)}
        res = H.resolve(bodies, obs, fajr_angle, isha_angle, highlat, raw["Dhuhr"], raw)
        # keep the day's own Time where the rules keep the real time (no rounding through a float)
        times = [t if t is not None and not res[n].estimated else
                 (ts.tt_jd(res[n].tt) if res[n].tt is not None else None) for n, t in zip(NAMES, times)]
        estimated = {n: r.estimated for n, r in res.items() if r.estimated}
        absent = {n: r.absent for n, r in res.items() if r.absent}

    moved = with_extras({n: float(t.tt) if t is not None else None for n, t in zip(NAMES, times)}, estimated, absent,
                        isha_interval_min, precaution_min)
    times = [t if n not in moved else ts.tt_jd(moved[n]) if moved[n] is not None else None
             for n, t in zip(NAMES, times)]
    return _events(bodies, obs, list(zip(NAMES, times)), estimated, absent)
