"""Observer geometry: topocentric vantage point, horizon dip, refraction.

`Observer.horizon_deg` is the airless altitude of a point (of the Sun or Moon) that is seen on the horizon. It lies
below the horizontal by the sum of three angles: the geometric dip of a sea-level horizon from the observer's height,
the terrestrial refraction along the low path from that horizon to their eye, and the astronomical refraction from
the horizon out to the Sun or Moon. Every rise / set search, the crescent, eclipse visibility and the exports read it
from here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

from skyfield.api import wgs84
from skyfield.earthlib import refraction

EARTH_R_M = 6_371_000.0
# Coefficient of terrestrial refraction (the ray's curvature over the Earth's): 0.17 is the value behind the
# navigators' dip of 1.76'·√h; the real value varies with the weather, from about 0.13 to 0.17 by day.
TERRESTRIAL_K = 0.17


@dataclass(frozen=True)
class Observer:
    """Where the observer stands and the air they look through. Immutable and hashable, so it can be part of a
    cache key (a day is recomputed only when the observer or the date changes).

    The derived values below are `cached_property`s: computed on first use and stored on the instance (this works
    on a frozen dataclass because the cache writes straight into `__dict__`). They are read for every position
    and search, so caching saves rebuilding the same geodetic point and refraction value many times a second.
    """
    lat: float
    lon: float
    ground_elev_m: float = 0.0
    observer_elev_m: float = 0.0
    use_observer_elev: bool = True   # which height drives position + horizon dip
    temperature_c: float = 10.0
    pressure_hpa: float = 1010.0

    @property
    def height_m(self) -> float:
        """The height that counts: eye height or ground height, as chosen by `use_observer_elev` (never below sea level)."""
        return max(0.0, self.observer_elev_m if self.use_observer_elev else self.ground_elev_m)

    @cached_property
    def topos(self):
        """The observer as a Skyfield WGS-84 geographic position."""
        return wgs84.latlon(self.lat, self.lon, elevation_m=self.height_m)

    def vantage(self, earth):
        """Earth + observer: the vector to call `.at(t).observe(body)` on for topocentric positions."""
        return earth + self.topos

    @cached_property
    def dip_deg(self) -> float:
        """Geometric dip of the sea-level-equivalent horizon at height h."""
        h = self.height_m
        return math.degrees(math.acos(EARTH_R_M / (EARTH_R_M + h))) if h > 0 else 0.0

    @cached_property
    def terrestrial_deg(self) -> float:
        """Terrestrial refraction from height h, in degrees: how much farther below the horizontal than the geometric
        dip a body can be and still be seen on the horizon, because light bends on its long, low path from there to
        the eye. A ray of curvature k/R that grazes the sea-level horizon turns by dip·k/√(1 − k) on the way and
        arrives dip·√(1 − k) below the horizontal (the horizon itself looks a little higher than without air), so
        before the bend it came from dip/√(1 − k) down: this is that minus the geometric dip. 0 at sea level; 6.2' at
        1100 m. Part of the refraction: an export that leaves refraction out leaves this out too."""
        return self.dip_deg * (1.0 / math.sqrt(1.0 - TERRESTRIAL_K) - 1.0)

    @cached_property
    def refraction_deg(self) -> float:
        """Atmospheric refraction at the horizon for the configured T and P."""
        return float(refraction(0.0, self.temperature_c, self.pressure_hpa))

    @cached_property
    def horizon_deg(self) -> float:
        """Geometric altitude of the sky/land boundary for a point source, in degrees (negative): astronomical
        refraction, geometric dip and terrestrial refraction together."""
        return -(self.refraction_deg + self.dip_deg + self.terrestrial_deg)
