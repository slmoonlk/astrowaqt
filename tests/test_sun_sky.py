"""A year of the Sun's positions (core.sun_sky): the interpolated table against Skyfield, the
equation of time and declination."""
import numpy as np
import pytest

from astrowaqt.config import paths
from astrowaqt.core import sun_sky
from astrowaqt.core.ephemeris import EphemerisManager
from astrowaqt.core.observer import Observer
from astrowaqt.core.timescale import ts

COLOMBO = Observer(6.9333, 79.8667, 5)


@pytest.fixture(scope="module")
def bodies():
    return EphemerisManager(paths.DATA_DIR).bodies(ts.utc(2026, 7, 1))


@pytest.fixture(scope="module")
def sky(bodies):
    return sun_sky.compute_sky(bodies, COLOMBO, 2026, 5.5)


def test_shape_and_dates(sky):
    assert sky.alt.shape == sky.az.shape == (365, 24 * 60 // sun_sky.STEP_MIN + 1)
    assert sky.dates[0] == (1, 1) and sky.dates[-1] == (12, 31) and sky.index(2, 29) is None
    assert sky.column(12) == 72 and sky.hours(72) == 12 and sky.column(30) == 144


def test_table_matches_skyfield(bodies, sky):
    """Every sample within 0.005° of Skyfield's topocentric apparent position (the table is interpolated and
    geocentric); `at` between samples too."""
    earth, sun, _ = bodies
    v = COLOMBO.vantage(earth)
    rng = np.random.default_rng(7)
    i, k = rng.integers(0, 365, 200), rng.integers(0, sky.alt.shape[1], 200)
    alt, az, _ = v.at(ts.tt_jd(sky.day_tt[i] + k * sky.step / 1440)).observe(sun).apparent().altaz()
    assert np.abs(sky.alt[i, k] - alt.degrees).max() < 0.005
    daz = np.abs((sky.az[i, k] - az.degrees + 180) % 360 - 180) * np.cos(np.radians(alt.degrees))
    assert daz.max() < 0.005
    day = sky.index(11, 25)
    a, z, _ = v.at(ts.tt_jd(sky.tt(day, 15 + 40 / 60))).observe(sun).apparent().altaz()
    got = sky.at(day, 15 + 40 / 60)
    assert got[0] == pytest.approx(a.degrees, abs=0.01) and got[1] == pytest.approx(z.degrees, abs=0.01)


def test_equation_of_time_and_declination(sky):
    """The equation of time runs from about −14.2 min (mid February) to +16.4 min (early November); the declination
    reaches ±23.44° at the solstices."""
    assert sky.eot.min() == pytest.approx(-14.2, abs=0.1) and sky.eot.max() == pytest.approx(16.4, abs=0.1)
    assert sky.dates[int(np.argmin(sky.eot))][0] == 2 and sky.dates[int(np.argmax(sky.eot))][0] == 11
    assert sky.dec.max() == pytest.approx(23.44, abs=0.01) and sky.dec.min() == pytest.approx(-23.44, abs=0.01)



def test_moon_apparent_diameter():
    """29.4 arcminutes at the farthest, 33.5 at the closest."""
    from astrowaqt.core.moon import CLOSEST_KM, FARTHEST_KM, apparent_diameter_arcmin
    assert apparent_diameter_arcmin(FARTHEST_KM) == pytest.approx(29.4, abs=0.05)
    assert apparent_diameter_arcmin(CLOSEST_KM) == pytest.approx(33.5, abs=0.05)


def test_level_crossings():
    """Rising and setting crossings of a level, interpolated linearly between the samples; none when the curve
    stays on one side."""
    from astrowaqt.core.sun import level_crossings
    hours, alts = [0, 6, 12, 18, 24], [-30, -6, 60, -10, -30]
    rise, fall = level_crossings(hours, alts, -18)
    assert rise == (pytest.approx(3.0), True) and fall == (pytest.approx(20.4), False)
    assert level_crossings(hours, alts, 0) == [(pytest.approx(6 + 6 * 6 / 66), True), (pytest.approx(12 + 6 * 60 / 70), False)]
    assert level_crossings(hours, alts, -40) == []
