"""The official Umm al-Qura calendar of Saudi Arabia, 1343-1500 AH (1 August 1924 to 16 November 2077), as published
(GUI-free).

The AstroWaqt app also computes Umm al-Qura by its rule (method "uaq": at Mecca on the 29th, the new moon before
sunset and the Moon setting after the Sun). This module holds the published months next to it, so the two can be
compared. They should, before 1423 AH: until 1420 Saudi Arabia used other rules (the official table
is what was printed, not a rule), and 1420-1422 asked only that the Moon set after the Sun; the computed months differ
in about one month in four there. From 1423 AH the rule is the one the app computes, and the two agree but for a few
evenings too close to call (to 1500 AH three: the new moon minutes before sunset, or the Moon setting minutes before
the Sun), where the published date stands.

The table is `assets/umm_al_qura/months.json`: the day number of 1 Muharram 1343 and each year's twelve month
lengths. It comes from hijridate 2.6.0 (MIT, Mohammed Alshehri), compiled from archived Umm al-Qura newspapers and
KACST tables; 1401/2 to 1500 AH agree month for month with Microsoft .NET's UmAlQuraCalendar, an independent copy.
Day numbers are Julian Day Numbers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from astrowaqt.config import paths

from . import hijri as H

FIRST_RULE_YEAR = 1423      # AH: the rule the app computes (new moon before sunset, Moon setting after the Sun at
                            # Mecca) holds from here; 1420-1422 asked only that the Moon set after the Sun, and before
                            # 1420 other rules (and the printed table itself) decided


@dataclass(frozen=True)
class Official:
    """One month of the official table: lunation `n`, the day number of its 1st and its length in days."""
    n: int
    start: int
    days: int

    @property
    def last(self) -> int:
        """The day number of the month's last day."""
        return self.start + self.days - 1


@lru_cache(maxsize=1)
def _table() -> tuple[int, tuple[int, ...]]:
    """(lunation number of the first month, the 1st of each month as a day number plus the day after the last month),
    read once. Empty when the file is missing or does not read."""
    try:
        with open(paths.UMM_AL_QURA_FILE, encoding="utf-8") as f:
            data = json.load(f)
        year = int(data["first_year"])
        starts = [int(data["first_start_jdn"])]
        for y in range(year, year + len(data["lengths"])):
            for days in data["lengths"][str(y)]:
                starts.append(starts[-1] + int(days))
    except (OSError, ValueError, KeyError, TypeError):
        return 0, ()
    return H.iln(year, 1), tuple(starts)


def span() -> tuple[int, int] | None:
    """(first, last) lunation number the official table holds, or None without the table."""
    n0, starts = _table()
    return (n0, n0 + len(starts) - 2) if starts else None


def official(n: int) -> Official | None:
    """Lunation `n` as the official table has it, or None outside 1343-1500 AH (or without the table). The early
    years hold a few months of 28 or 31 days, as printed."""
    n0, starts = _table()
    i = n - n0
    if not starts or not 0 <= i < len(starts) - 1:
        return None
    return Official(n, starts[i], starts[i + 1] - starts[i])


def months(first: int, last: int) -> dict[int, Official]:
    """The official months of lunations `first` to `last` that the table holds, by lunation (empty outside it)."""
    return {n: o for n in range(first, last + 1) if (o := official(n)) is not None}
