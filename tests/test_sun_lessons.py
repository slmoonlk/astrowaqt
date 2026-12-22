"""Season markers (core.sun_lessons): the year's equinoxes and solstices."""
import pytest

from astrowaqt.config import paths
from astrowaqt.core import sun_lessons as L
from astrowaqt.core.ephemeris import EphemerisManager
from astrowaqt.core.timescale import ts

@pytest.fixture(scope="module")
def bodies():
    return EphemerisManager(paths.DATA_DIR).bodies(ts.utc(2026, 6, 1))


def test_season_times(bodies):
    s = L.season_times(bodies, 2026)
    assert list(s) == ["mar", "jun", "sep", "dec"]
    assert s["mar"].utc_strftime("%m-%d") == "03-20" and s["jun"].utc_strftime("%m-%d") == "06-21"
    assert s["sep"].utc_strftime("%m-%d") == "09-23" and s["dec"].utc_strftime("%m-%d") == "12-21"
