"""Crescent visibility (core.crescent): one evening at a place, and the criteria's class boundaries."""
import numpy as np
import pytest

from astrowaqt.config import paths
from astrowaqt.core import crescent as Cr
from astrowaqt.core.ephemeris import EphemerisManager
from astrowaqt.core.moon import phase_events
from astrowaqt.core.observer import Observer
from astrowaqt.core.timescale import CivilDate, ts

COLOMBO = Observer(6.9333, 79.8667, 7, 50, True, 27, 1010.13)


@pytest.fixture(scope="module")
def bodies():
    return EphemerisManager(paths.DATA_DIR).bodies(ts.utc(2026, 1, 19))


def test_evenings_after_the_january_2026_new_moon(bodies):
    """The same verdicts as the Moon export's crescent table: 19 Jan 2026 in Colombo is Yallop D, Odeh C."""
    conj = next(e.time.tt for e in phase_events(bodies, ts.utc(2026, 1, 1), ts.utc(2026, 2, 1)) if e.phase == 0)
    before = Cr.evening(bodies, COLOMBO, CivilDate(2026, 1, 18), 5.5, conj)
    assert before.why_not == "before the new moon" and before.visible_words.startswith("not visible")
    first = Cr.evening(bodies, COLOMBO, CivilDate(2026, 1, 19), 5.5, conj)
    assert first.yallop[0] == "D" and first.odeh[0] == "C" and not first.why_not
    assert first.lag > 0 and 15 < first.age < 20
    assert first.best.tt == pytest.approx(first.sunset.tt + 4 / 9 * (first.moonset.tt - first.sunset.tt))
    second = Cr.evening(bodies, COLOMBO, CivilDate(2026, 1, 20), 5.5, conj)
    assert second.yallop[0] == "A" and second.geo["width"] > first.geo["width"]


def test_boundaries():
    for q, code, _words in Cr.YALLOP[:-1]:
        arcv = float(Cr.yallop_arcv(0.5, q))
        # just above a boundary is that class, just below is the next one down
        assert Cr.yallop_class((arcv + 0.01 - (Cr.YALLOP_BASE + float(Cr.width_term(0.5)))) / 10)[0] == code


def test_bright_limb_and_tilt():
    """The lit side faces the Sun: straight below gives horns up (−90°, tilt 0); the Sun down and to the right
    (higher azimuth) turns it toward the right."""
    assert Cr.bright_limb(10.0, 270.0, -5.0, 270.0) == pytest.approx(-90.0)
    assert Cr.tilt(Cr.bright_limb(10.0, 270.0, -5.0, 270.0)) == pytest.approx(0.0)
    limb = Cr.bright_limb(10.06, 272.95, -9.52, 285.76)          # Colombo, 14 Aug 2026 at the best time
    assert -90.0 < limb < 0.0 and Cr.tilt(limb) == pytest.approx(33.9, abs=0.5)
    assert Cr.tilt(Cr.bright_limb(10.0, 270.0, 0.0, 300.0)) > 60.0


def test_evening_track(bodies):
    """The evening's paths: sunset to after moonset, the Moon at the horizon at moonset, the distance kept."""
    conj = next(e.time.tt for e in phase_events(bodies, ts.utc(2026, 1, 1), ts.utc(2026, 2, 1)) if e.phase == 0)
    ev = Cr.evening(bodies, COLOMBO, CivilDate(2026, 1, 20), 5.5, conj)
    tr = Cr.evening_track(bodies, COLOMBO, ev)
    assert tr["tt"][0] < ev.sunset.tt < ev.moonset.tt < tr["tt"][-1]
    assert abs(float(np.interp(ev.moonset.tt, tr["tt"], tr["moon_alt"]))) < 1.5   # airless: about −0.8° at moonset
    assert 356_000 < ev.geo["dist"] < 407_000


def test_danjon_limits_per_author():
    """Each author's own Danjon limit (apparent elongation): Odeh (2004) 6.4°, Yallop (1997) 7° (his geocentric ARCL
    8° with 1° of parallax); none for the sunset criteria, which have their own elongation limits."""
    assert Cr.DANJON == {"odeh": 6.4, "yallop": 7.0}
    assert Cr.MABIMS_LIMITS[1] == 6.4 and Cr.LIMITS == {"mabims": Cr.MABIMS_LIMITS}


def test_arcv_bounds_restate_the_zones_in_degrees():
    """Odeh's and Yallop's zone limits as arcs of vision for one width: an ARCV just over a bound reads that zone,
    just under it the next; the height V and q are measured from is the bound at V = 0 / q = 0."""
    for key, bands, cls, k in (("odeh", Cr.ODEH, Cr.odeh_class, 1.0), ("yallop", Cr.YALLOP, Cr.yallop_class, 10.0)):
        w = 0.57
        least = Cr.least_arcv(key, w)
        bounds = Cr.arcv_bounds(key, w)
        assert len(bounds) == len(bands) and bounds[-1] == -np.inf and list(bounds) == sorted(bounds, reverse=True)
        for b, (_low, code, _words) in zip(bounds[:-1], bands):
            assert cls((b + 0.001 - least) / k)[0] == code
            assert cls((b - 0.001 - least) / k)[0] != code
    # 7.1651 - 6.3226 W + 0.7319 W² - 0.1018 W³ at W = 0.57′
    assert Cr.least_arcv("odeh", 0.57) == pytest.approx(7.1651 - 3.603882 + 0.237794 - 0.018853, abs=1e-6)
    with pytest.raises(KeyError):
        Cr.arcv_bounds("mabims", 0.5)


def test_geocentric_alt_at_the_zenith_is_90_not_nan():
    import numpy as np
    from astrowaqt.core.crescent import geocentric_alt
    lats = np.linspace(-89, 89, 3561)
    # a body on the meridian (RA = sidereal time + longitude / 15) with dec == lat stands at the zenith
    alts = np.array([geocentric_alt(5.0, lat, 5.0, float(lat), 0.0) for lat in lats])
    assert not np.isnan(alts).any() and np.allclose(alts, 90.0)


def test_short_moon_evening_has_its_moonset():
    """Reykjavik, 6 June 2027: the Moon is down for under 6 hours, and its set 2.6 h after sunset must be found (it
    was "no moonset", though the crescent is easy to see)."""
    obs = Observer(64.1466, -21.9426, 0, 0, True, 5, 1005)
    b = EphemerisManager(paths.DATA_DIR).bodies(ts.utc(2027, 6, 6))
    conj = next(e.time.tt for e in phase_events(b, ts.utc(2027, 6, 1), ts.utc(2027, 6, 10)) if e.phase == 0)
    ev = Cr.evening(b, obs, CivilDate(2027, 6, 6), 0.0, conj)
    assert not ev.why_not and ev.yallop[0] == "A" and ev.odeh[0] == "A"
    assert ev.moonset.tt == pytest.approx(ts.utc(2027, 6, 7, 2, 18, 49.858).tt, abs=0.002 / 86400)
    assert ev.lag == pytest.approx(2.59384, abs=1e-5)
