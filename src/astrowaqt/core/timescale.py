"""Shared Skyfield timescale and civil-date helpers.

Skyfield's builtin timescale uses the Julian calendar before 1582-10-15
(its default `julian_calendar_cutoff`), so ancient dates are handled
without Python's proleptic-Gregorian `datetime`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from skyfield.api import load
from skyfield.timelib import GREGORIAN_START, Timescale, compute_calendar_date, julian_day

from astrowaqt.config import paths

FINALS_FILE = paths.DATA_DIR / "finals2000A.all"


def timescale_from_finals(path) -> Timescale:
    """Timescale built from a local IERS finals2000A.all, offline (Skyfield's own loader would download it)."""
    from skyfield.data import iers
    with open(path, "rb") as f:
        utc_mjd, dut1 = iers.parse_dut1_from_finals_all(f)
    daily_tt, daily_delta_t, leap_dates, leap_offsets = iers.build_timescale_arrays(utc_mjd, dut1)
    return Timescale((daily_tt, daily_delta_t), leap_dates, leap_offsets)


def _build_timescale(path=None):
    """Use the IERS finals file when present and at least as recent as Skyfield's bundled table.

    Returns (timescale, source, reason) with source "file" or "builtin"; `reason` explains a fallback.
    """
    path = FINALS_FILE if path is None else path
    builtin = load.timescale(builtin=True)
    if not path.exists():
        return builtin, "builtin", "file not found"
    try:
        local = timescale_from_finals(path)
    except Exception:                # unreadable / truncated file: fall back to the bundled data
        return builtin, "builtin", "the file could not be read as finals2000A.all"
    if local.delta_t_function.table_tt[-1] < builtin.delta_t_function.table_tt[-1]:
        return builtin, "builtin", "the file is older than Skyfield's bundled data"
    return local, "file", ""


ts, TIMESCALE_SOURCE, TIMESCALE_REASON = _build_timescale()   # "file" or "builtin" (bundled with Skyfield)
ts.julian_calendar_cutoff = GREGORIAN_START
TIMESCALE_REV = 0                              # bumped whenever the Earth-rotation data is reloaded


def use_finals(path) -> None:
    """Switch to another finals2000A.all at runtime. The shared `ts` object keeps its identity,
    so every module that imported it sees the new data; caches keyed on TIMESCALE_REV recompute."""
    global FINALS_FILE, TIMESCALE_SOURCE, TIMESCALE_REASON, TIMESCALE_REV
    from pathlib import Path
    path = Path(path)
    new, source, reason = _build_timescale(path)
    cutoff = ts.julian_calendar_cutoff
    ts.__dict__.update(new.__dict__)
    ts.julian_calendar_cutoff = cutoff
    FINALS_FILE, TIMESCALE_SOURCE, TIMESCALE_REASON = path, source, reason
    TIMESCALE_REV += 1
    from . import deltat
    deltat.refresh()

MIN_YEAR = 1                    # the app's earliest year (DE441 part 1 reaches far earlier; the calendars start here)
DEFAULT_MAX_YEAR = 2150         # the year DE442s ends in (2150-01-20): the last with any file (`ephemeris.END_CAP_JD`)
MAX_YEAR = DEFAULT_MAX_YEAR     # the last supported year: 2150, or earlier when the modern file in use ends earlier
MIN_JD = 1721423.0              # about 1 January of year 1 (the UTC-scale Julian Dates the JD field takes)
MAX_JD = 2506353.0              # the last Julian Date the JD field takes (2150-01-21: DE442s's end)


def set_ephemeris_end(end_tdb_jd: float | None) -> None:
    """Make the end of the modern ephemeris in use (TDB Julian Date; None: none installed) the end of the supported
    range, `MAX_YEAR` and `MAX_JD`, never past 2150 (the end of DE442s, `ephemeris.END_CAP_JD`): read by every year
    check, field and stepper of the app. Modules read them as ``timescale.MAX_YEAR`` when they check, never
    ``from timescale import MAX_YEAR``."""
    global MAX_YEAR, MAX_JD
    MAX_YEAR, MAX_JD = DEFAULT_MAX_YEAR, 2506353.0
    if end_tdb_jd is not None and end_tdb_jd < MAX_JD:                     # a modern file that ends sooner
        MAX_YEAR, MAX_JD = to_civil(ts.tdb_jd(end_tdb_jd), 0.0).year, float(end_tdb_jd)

WEEKDAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


@dataclass(frozen=True)
class CivilDate:
    """A calendar date and clock time, no time zone attached (Julian calendar before 1582-10-15)."""
    year: int
    month: int
    day: int
    hour: int = 0
    minute: int = 0
    second: float = 0.0

    @property
    def seconds_of_day(self) -> float:
        """Seconds since midnight."""
        return self.hour * 3600 + self.minute * 60 + self.second


# ---- civil time scale: UTC where it is defined, UT1 elsewhere ----
# UTC (atomic time kept within 0.9 s of the Earth's rotation by leap seconds) exists from 1972-01-01, and its
# leap seconds are known only as far as the IERS data reaches. Outside that span Skyfield keeps TT - UTC frozen
# (42.184 s before 1972, the last value after the data), so its "UTC" drifts away from the Earth's rotation by
# ΔT minus that constant: ~44 s in 1900, ~1.5 h in the year 500. There the civil clock is UT1 instead (mean
# solar time at Greenwich, as in historical eclipse tables), so local noon stays local noon in every century.
# At both switch points UTC and UT1 agree to within 0.9 s.
UTC_START_TT = float(ts.utc(1972, 1, 1).tt)


def utc_end_tt() -> float:
    """TT of the end of the loaded Earth-rotation data (changes when another IERS file is loaded)."""
    return float(ts.delta_t_function.table_tt[-1])


def in_utc_era(t) -> bool:
    """True when the civil clock is UTC at this instant, False when it is UT1."""
    return UTC_START_TT <= float(t.tt) <= utc_end_tt()


def civil_scale(t) -> str:
    """"UTC" or "UT1": the time scale the clock shows at this instant."""
    return "UTC" if in_utc_era(t) else "UT1"


def utc_time(c: CivilDate, utc_offset_hours: float = 0.0):
    """Local civil date/time at the given offset -> Skyfield Time. Local time is UTC + offset inside the UTC
    era and UT1 + offset outside it (see `in_utc_era`)."""
    args = (c.year, c.month, c.day, c.hour - utc_offset_hours, c.minute, c.second)
    t = ts.utc(*args)
    return t if in_utc_era(t) else ts.ut1(*args)


def _ut1_civil(t, utc_offset_hours: float) -> CivilDate:
    """UT1 + offset as a calendar date (Julian before 1582-10-15), to the millisecond. Built from the Time's
    whole day and fraction: a single-float JD (~2.4e6) would leave errors near a millisecond."""
    whole = math.floor(float(t.whole))
    f = (float(t.whole) - whole) + float(t.ut1_fraction) + utc_offset_hours / 24.0 + 0.5   # JD day starts at noon
    k = math.floor(f)
    day, sod = whole + k, round((f - k) * 86400.0, 3)
    if sod >= 86400.0:
        day, sod = day + 1, 0.0
    y, mo, d = compute_calendar_date(day, GREGORIAN_START)
    h, rem = divmod(sod, 3600.0)
    mi, s = divmod(rem, 60.0)
    return CivilDate(int(y), int(mo), int(d), int(h), int(mi), round(s, 3))


def to_civil(t, utc_offset_hours: float = 0.0) -> CivilDate:
    """Skyfield Time -> civil date/time at the given offset (second rounded); UTC or UT1 as in `utc_time`."""
    if not in_utc_era(t):
        return _ut1_civil(t, utc_offset_hours)
    # Shift by the offset in the Time's own two-part form (whole day + fraction): a single-float JD loses ~1 ms,
    # which showed e.g. 03:16:57 as 03:16:56.999 (displayed as :56).
    shift = utc_offset_hours / 24.0
    y, mo, d, h, mi, s = ts.tt_jd(t.whole, t.tt_fraction + shift).utc
    s = round(float(s), 3)
    if s >= 60.0:
        # e.g. 06:29:59.9999 rounds to 60.000: carry into the next minute (never show ":60" outside a leap second)
        y, mo, d, h, mi, s = ts.tt_jd(t.whole, t.tt_fraction + shift + 0.0006 / 86400.0).utc
        s = round(float(s), 3) if float(s) < 59.9995 else 0.0
    return CivilDate(int(y), int(mo), int(d), int(h), int(mi), s)


def day_bounds(c: CivilDate, utc_offset_hours: float):
    """Local midnight → next local midnight as Skyfield Times."""
    t0 = utc_time(CivilDate(c.year, c.month, c.day), utc_offset_hours)
    # The next *calendar* day: "day + 1" is wrong at the 1582 Julian -> Gregorian change (4 Oct is followed by 15 Oct).
    nxt = to_civil(ts.tt_jd(utc_time(CivilDate(c.year, c.month, c.day, 12), 0).tt + 1.0), 0)
    t1 = utc_time(CivilDate(nxt.year, nxt.month, nxt.day), utc_offset_hours)
    return t0, t1


def weekday(year: int, month: int, day: int) -> int:
    """0=Monday … 6=Sunday, valid for Julian & Gregorian per Skyfield rules."""
    t = ts.utc(year, month, day, 12)
    return int(t.tt + 0.5) % 7  # floor(JD+0.5) mod 7 → 0=Monday


def proleptic_gregorian(year: int, month: int, day: int) -> tuple[int, int, int] | None:
    """The proleptic Gregorian date of a civil date that the app shows in the Julian calendar (before
    1582-10-15); None for dates already in the Gregorian calendar. Same day, so the same weekday and time."""
    jdn = julian_day(year, month, day, GREGORIAN_START)       # Julian calendar before the cutover
    if jdn >= GREGORIAN_START:
        return None
    y, m, d = compute_calendar_date(jdn)                      # no cutoff: proleptic Gregorian
    return int(y), int(m), int(d)


def delta_t(t) -> float:
    """ΔT = TT − UT1 in seconds at `t`."""
    return float(t.delta_t)


def jd(t) -> float:
    """Julian Date of the civil clock: JD(UTC) inside the UTC era (the value online converters call "JD"),
    JD(UT1) outside it, matching the UTC / UT1 row of the clock."""
    if not in_utc_era(t):
        return float(t.ut1)
    y, mo, d, h, mi, s = t.utc
    return julian_day(int(y), int(mo), int(d), GREGORIAN_START) - 0.5 + (h * 3600 + mi * 60 + s) / 86400.0


def time_from_jd(value: float):
    """Inverse of :func:`jd`: Skyfield Time for a Julian Date of the civil clock (UTC or UT1)."""
    x = value + 0.5
    day = math.floor(x)
    y, mo, d = compute_calendar_date(day, GREGORIAN_START)
    t = ts.utc(y, mo, d, 0, 0, (x - day) * 86400.0)
    return t if in_utc_era(t) else ts.ut1_jd(value)
