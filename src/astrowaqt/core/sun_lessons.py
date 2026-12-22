"""The year's season markers for teaching (GUI-free).

- `season_times`: the year's equinoxes and solstices (Skyfield's almanac), for showing the Sun on them.

Times are Skyfield Times.
"""
from __future__ import annotations

from skyfield import almanac

from . import sun as S
from .timescale import ts

SEASONS = (("mar", "March equinox"), ("jun", "June solstice"), ("sep", "September equinox"),
           ("dec", "December solstice"))


def season_times(bodies, year: int) -> dict[str, object]:
    """The equinoxes and solstices of UTC year `year`: {"mar": Time, "jun": ..., "sep": ..., "dec": ...}."""
    t, kind = almanac.find_discrete(ts.utc(year, 1, 1), ts.utc(year + 1, 1, 1), almanac.seasons(S.bodies_eph(bodies)))
    keys = [k for k, _label in SEASONS]
    return {keys[int(k)]: t[i] for i, k in enumerate(kind)}
