"""A year of local noons (core.sun_year): times against Skyfield's transit search, zenith passages,
the noon shadow."""
import pytest

from astrowaqt.config import paths
from astrowaqt.core import sun, sun_year
from astrowaqt.core.ephemeris import EphemerisManager
from astrowaqt.core.observer import Observer
from astrowaqt.core.timescale import to_civil, ts

MAKKAH = Observer(21.4225, 39.8262)


@pytest.fixture(scope="module")
def bodies():
    return EphemerisManager(paths.DATA_DIR).bodies(ts.utc(2026, 7, 1))


@pytest.fixture(scope="module")
def makkah(bodies):
    return sun_year.compute_year(bodies, MAKKAH, 2026, 3)


def test_noons_match_the_transit_search(bodies, makkah):
    """One noon per local day, each within 10 ms of the transit search; the midnight after it is below the
    horizon and the noon above it (Makkah never has the Sun up at midnight)."""
    y = makkah
    assert len(y.dates) == 365 and y.dates[0] == (1, 1) and y.dates[-1] == (12, 31)
    ref = sun.transits(bodies, MAKKAH, ts.utc(2025, 12, 31, 21), ts.utc(2026, 12, 31, 21))
    assert len(ref) == 365
    assert max(abs(a - r.tt) for a, r in zip(y.noons.tt, ref)) * 86400 < 0.01
    assert all(-90 <= lo < 0 < hi for lo, hi in zip(y.low_alt, y.noon_alt))
    assert y.noon_dec[y.index(6, 21)] == pytest.approx(23.44, abs=0.01)                  # the June solstice
    assert y.month(2) == list(range(31, 59)) and y.index(2, 30) is None


def test_zenith_passages_at_makkah(makkah):
    """The two days the Sun stands over the Kaaba at noon: 28 May about 12:18 and 15 July about 12:27."""
    y = makkah
    assert [y.dates[i] for i in y.zenith] == [(5, 28), (7, 15)]
    may, july = (to_civil(y.noons[i], 3) for i in y.zenith)
    assert (may.hour, may.minute) == (12, 17) and (july.hour, july.minute) == (12, 26)
    assert all(y.noon_alt[i] > 89.9 for i in y.zenith)
    assert not y.north[y.index(5, 1)] and y.north[y.index(6, 21)]          # Sun south of the zenith, then north


@pytest.mark.parametrize("lat, lon, off, hi", [(51.5, -0.13, 0, 61.94), (-33.87, 151.21, 10, 79.57)])
def test_no_zenith_passage_outside_the_tropics(bodies, lat, lon, off, hi):
    y = sun_year.compute_year(bodies, Observer(lat, lon), 2026, off)
    assert y.zenith == [] and y.noon_alt.max() == pytest.approx(hi, abs=0.02)
    assert y.north.all() if lat < 0 else not y.north.any()                    # always on the equator's side


def test_polar_night_noon_is_below_the_horizon(bodies):
    y = sun_year.compute_year(bodies, Observer(69.65, 18.96), 2026, 1)        # Tromsø
    assert y.noon_alt[y.index(12, 21)] < 0 < y.low_alt[y.index(6, 21)]        # polar night, midnight Sun


def test_shadow_length():
    assert sun_year.shadow_length(45) == pytest.approx(1.0)
    assert sun_year.shadow_length(30, 2) == pytest.approx(3.4641, abs=1e-4)
    assert sun_year.shadow_length(0) is None and sun_year.shadow_length(-5) is None


def test_overhead_point_at_colombo_passages(bodies):
    """At Colombo's 2026 zenith passages the Sun is overhead at noon on Colombo's meridian, 8.7 km and 17.0 km south;
    the overhead point crosses Colombo's latitude about 5 h after the April noon (moving north, far to the west) and
    about 10 h before the September one (moving south, over the Pacific)."""
    obs = Observer(6.9333, 79.8667, 5)
    y = sun_year.compute_year(bodies, obs, 2026, 5.5)
    april, september = y.passages
    assert len(y.passages) == len(y.zenith) == 2
    for p in y.passages:
        assert p.lon == pytest.approx(obs.lon, abs=0.001) and not p.north                    # due south, at noon
        lat, _lon = sun_year.subsolar(bodies[0], bodies[1], p.cross)
        assert lat == pytest.approx(obs.lat, abs=1e-6)                                        # it crosses there
    assert april.lat == pytest.approx(6.8549, abs=1e-4) and april.km == pytest.approx(8.67, abs=0.01)
    assert september.lat == pytest.approx(6.7798, abs=1e-4) and september.km == pytest.approx(16.97, abs=0.01)
    assert april.northward and not september.northward
    hours = [(p.cross.tt - y.noons[i].tt) * 24 for p, i in zip(y.passages, y.zenith)]
    assert hours[0] == pytest.approx(5.01, abs=0.01) and hours[1] == pytest.approx(-9.94, abs=0.01)
    assert april.cross_lon == pytest.approx(4.76, abs=0.01) and september.cross_lon == pytest.approx(-130.96, abs=0.01)


def test_no_passages_outside_the_tropics(bodies):
    y = sun_year.compute_year(bodies, Observer(51.5, -0.13), 2026, 0)
    assert y.zenith == [] and list(y.passages) == []

