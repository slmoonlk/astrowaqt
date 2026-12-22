"""The Sun's passages over the Kaaba and its antipode, and the exact Qibla alignment near them (core.qibla)."""
import pytest

from astrowaqt.config import paths
from astrowaqt.core.ephemeris import EphemerisManager
from astrowaqt.core.observer import Observer
from astrowaqt.core.qibla import kaaba_day, kaaba_moments
from astrowaqt.core.timescale import to_civil, ts

COLOMBO = Observer(6.9333, 79.8667, 7)


@pytest.fixture(scope="module")
def bodies():
    return EphemerisManager(paths.DATA_DIR).bodies(ts.utc(2026, 7, 1))


def _local(t):
    c = to_civil(t, 5.5)
    return (c.month, c.day, c.hour, c.minute, int(c.second))


def test_kaaba_moments_2026(bodies):
    """Four a year: over the antipode in January and November, over the Kaaba in late May and mid-July."""
    m = kaaba_moments(bodies, 2026)
    assert [(_local(t)[:2], over) for t, over in m] == [((1, 14), False), ((5, 28), True), ((7, 15), True),
                                                         ((11, 29), False)]
    assert _local(m[1][0]) == (5, 28, 14, 47, 57)                          # Makkah noon, in Colombo time


def test_kaaba_day_seen_from_colombo(bodies):
    """28 May 2026: the Sun is 48.7 degrees up in Colombo and stands exactly in the Qibla direction 2.5 minutes
    after the passage (the point under the Sun passes 7.5 km north of the Kaaba); 29 Nov is at night there."""
    m = kaaba_moments(bodies, 2026)
    may = kaaba_day(bodies, COLOMBO, *m[1])
    assert may.usable and may.alt == pytest.approx(48.7, abs=0.2)
    assert may.align is not None and may.align.toward and _local(may.align.time) == (5, 28, 14, 50, 26)
    assert may.zenith_off == pytest.approx(7.5 / 111.2, abs=0.02)            # 7.5 km off the zenith at the Kaaba
    nov = kaaba_day(bodies, COLOMBO, *m[3])
    assert not nov.usable and nov.align is None
