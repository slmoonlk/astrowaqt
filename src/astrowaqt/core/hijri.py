"""Islamic (Hijri) months: their names, the Islamic lunation number and each month's
conjunction (GUI-free).

A month is named by its Hijri year and number (1 Muharram ... 12 Dhu al-Hijjah). The Islamic lunation number
(ILN) counts the months from 1 Muharram 1 AH (ILN 1): ILN = 12 (year - 1) + month, so Rajab 1448 is ILN 17371.
Each ILN has one conjunction (new moon) shortly before its first day; it is found from the mean lunation
(Meeus, Astronomical Algorithms ch. 49, k = 0 at the new moon of 2000 January 6) and then searched for in the
ephemeris. ILN = k + 17038 (the new moon of Rajab 1448, 2026 December 9, is k = 333).

This is not a calendar: whether a month begins on a given day depends on the sighting and the authority (see the
crescent criteria in `core.crescent`). It only names the lunations, so a result can say which month's crescent it
belongs to. Times are TT Julian Dates.
"""
from __future__ import annotations

from .moon import phase_events
from .timescale import ts

# (long name, short code): the long name everywhere there is room, the three-letter code in tight spaces
MONTHS = (("Muharram", "MUH"), ("Safar", "SAF"), ("Rabi' al-Awwal", "RB1"), ("Rabi' al-Akhir", "RB2"),
          ("Jumada al-Ula", "JM1"), ("Jumada al-Akhirah", "JM2"), ("Rajab", "RAJ"), ("Sha'ban", "SHB"),
          ("Ramadan", "RAM"), ("Shawwal", "SHW"), ("Dhu al-Qa'dah", "DHQ"), ("Dhu al-Hijjah", "DHJ"))
MEAN_K0 = 2451550.09766                  # TT JD of mean new moon k = 0 (Meeus 49.1)
SYNODIC = 29.530588861                   # mean synodic month, days
ILN_K = 17038                            # ILN - k
SEARCH_D = 1.5                           # the true new moon is within ±15 hours of the mean one; search ±1.5 days


def iln(year: int, month: int) -> int:
    """The Islamic lunation number of Hijri `month` (1-12) of `year`."""
    return 12 * (year - 1) + month


def year_month(n: int) -> tuple[int, int]:
    """(Hijri year, month 1-12) of Islamic lunation number `n`."""
    return (n - 1) // 12 + 1, (n - 1) % 12 + 1


def year_label(year: int) -> str:
    """The Hijri year as written: "1448", and "641 BH" for the years before 1 AH (year 0 is 1 BH, year -1 2 BH ...,
    the same numbering as BCE, which has no year 0 in the text)."""
    return str(year) if year >= 1 else f"{1 - year} BH"


def long_name(month: int) -> str:
    """The month's long name ("Rajab")."""
    return MONTHS[month - 1][0]


def short_name(month: int) -> str:
    """The month's three-letter code ("RAJ")."""
    return MONTHS[month - 1][1]


def mean_conjunction(n: int) -> float:
    """TT JD of the mean new moon that begins lunation `n` (within about 15 hours of the true one)."""
    return MEAN_K0 + SYNODIC * (n - ILN_K)


def conjunction(ephemeris, n: int) -> float:
    """TT JD of the true new moon (geocentric conjunction in ecliptic longitude) that begins lunation `n`. Raises
    the ephemeris manager's errors when its kernel does not cover the date, and LookupError if no new moon is found
    (cannot happen with a sound kernel)."""
    mean = mean_conjunction(n)
    t0, t1 = ts.tt_jd(mean - SEARCH_D), ts.tt_jd(mean + SEARCH_D)
    for e in phase_events(ephemeris.bodies(t0), t0, t1):
        if e.phase == 0:
            return float(e.time.tt)
    raise LookupError(f"no new moon near TT JD {mean:.2f}")


def conjunctions(ephemeris, n0: int, n1: int) -> dict[int, float]:
    """`conjunction` for every lunation from `n0` to `n1` inclusive, {n: TT JD}, in one phase search over the whole
    span (0.3 s for 26 lunations, a quarter of one search each). When one kernel does not cover the span (it crosses
    from one file to the next) each lunation is searched on its own. Raises as `conjunction` does."""
    t0, t1 = ts.tt_jd(mean_conjunction(n0) - SEARCH_D), ts.tt_jd(mean_conjunction(n1) + SEARCH_D)
    if ephemeris.kernel_for(t0) is not ephemeris.kernel_for(t1):
        return {n: conjunction(ephemeris, n) for n in range(n0, n1 + 1)}
    out: dict[int, float] = {}
    for e in phase_events(ephemeris.bodies(t0), t0, t1):
        if e.phase == 0:
            tt = float(e.time.tt)
            n = round((tt - MEAN_K0) / SYNODIC) + ILN_K              # the lunation whose mean new moon is nearest
            if n0 <= n <= n1 and abs(tt - mean_conjunction(n)) <= SEARCH_D:
                out[n] = tt
    missing = [n for n in range(n0, n1 + 1) if n not in out]
    if missing:
        raise LookupError(f"no new moon near TT JD {mean_conjunction(missing[0]):.2f}")
    return out


def current(tt: float, days_after: float = 3.0) -> int:
    """The lunation to show at TT JD `tt`: the first whose conjunction is at most `days_after` days ago (so the
    month just begun stays until its third evening has passed, then the next one comes). Uses the mean new moons,
    which is close enough to choose a month."""
    k = (tt - days_after - MEAN_K0) / SYNODIC
    return int(-(-k // 1)) + ILN_K                       # the first k whose mean new moon is not before tt - days
