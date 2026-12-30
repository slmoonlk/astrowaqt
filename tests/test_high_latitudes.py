"""High latitudes: a Moon that is up or down only briefly, a Sun that sets after local midnight, and the estimated Asr."""
import numpy as np
import pytest

from astrowaqt.config import paths
from astrowaqt.core import highlat as H, moon, prayer
from astrowaqt.core.ephemeris import EphemerisManager
from astrowaqt.core.observer import Observer
from astrowaqt.core.timescale import CivilDate, day_bounds, to_civil, ts, utc_time
from astrowaqt.export import calc as C

REYKJAVIK, TROMSO = Observer(64.1466, -21.9426, 0, 0, True, 5, 1005), Observer(69.6492, 18.9553, 0, 0, True, 3, 1010)
REYKJAVIK_JUNE = Observer(64.1466, -21.9426, 0, 0, True, 10, 1010)


@pytest.fixture(scope="module")
def eph():
    return EphemerisManager(paths.DATA_DIR)


def _day(eph, obs, y, m, d, off, rule=H.HighLatRule(), fajr=18.0, isha=18.0):
    c = CivilDate(y, m, d, 12)
    return {e.name: e for e in prayer.compute_prayers(eph.bodies(utc_time(c, off)), obs, c, off, fajr, isha,
                                                      highlat=rule)}


@pytest.mark.parametrize("place,off,day,rise,sets", [
    (TROMSO, 1, (2027, 1, 2), "06:17:47.536", "08:10:24.085"),          # up for less than two hours
    (TROMSO, 1, (2027, 1, 9), "12:18:57.231", "14:12:34.325"),
    (REYKJAVIK, 0, (2027, 1, 21), "13:52:19.822", "11:42:09.838"),      # down for little more than two hours
])
def test_short_moon_days_are_found(eph, place, off, day, rise, sets):
    """A Moon up or down for less than 6 hours has its rise and set (a 6-hour sampled search missed both). The times
    are the same formulas' searched every 10 minutes."""
    t0, t1 = day_bounds(CivilDate(*day), off)
    got = moon.rise_transit_set(eph.bodies(t0), place, t0, t1)
    for times, want in ((got[0], rise), (got[2], sets)):
        assert len(times) == 1
        h, m, s = want.split(":")
        assert (times[0].tt - t0.tt) * 86400 == pytest.approx(int(h) * 3600 + int(m) * 60 + float(s), abs=0.002)


@pytest.mark.parametrize("lat", [66.0, 78.0, -86.0])
@pytest.mark.parametrize("side", [1, -1])
def test_moon_grazing_the_horizon_is_found(eph, lat, side):
    """With the horizon 0.00001° under the Moon's highest point (or over its lowest) it is up (down) for a minute or
    so: both events are found, although that point is not at the meridian transit."""
    t0 = ts.utc(2027, 3, 10).tt
    earth, _sun, body = eph.bodies(ts.tt_jd(t0))
    v = Observer(lat, 20.0).vantage(earth)

    def alt(tt):
        return v.at(ts.tt_jd(tt)).observe(body).apparent().altaz()[0].degrees
    c, w = t0 + (0.5 if side == 1 else 1.0), 0.3         # close in on the turning point inside the window
    for _ in range(8):
        tt = np.linspace(c - w, c + w, 41)
        c, w = tt[np.argmax(side * alt(tt))], w / 8
    level = alt(np.array([c]))[0] - side * 1e-5
    rises, sets = moon.horizon_crossings(lambda tt: alt(tt) - level, t0, t0 + 1.2)
    first, last = (rises, sets) if side == 1 else (sets, rises)
    assert any(0 < c - a < 0.002 for a in first) and any(0 < b - c < 0.002 for b in last)


def test_maghrib_after_local_midnight_belongs_to_the_day_before(eph):
    """Reykjavik (UTC+0) in June: the Sun sets just after midnight. The Maghrib of 20 June is the one at 00:03 on the
    21st, after that day's Dhuhr, not the evening before's at 00:03 on the 20th. Isha as an interval follows it. The
    single day and both ways of computing a date range agree."""
    c = CivilDate(2026, 6, 20, 12)
    ev = {e.name: e for e in prayer.compute_prayers(eph.bodies(utc_time(c, 0)), REYKJAVIK_JUNE, c, 0, 18, 18,
                                                    isha_interval_min=90, highlat=H.HighLatRule())}
    m, i = to_civil(ev["Maghrib"].time, 0), to_civil(ev["Isha"].time, 0)
    assert (m.day, m.hour, m.minute) == (21, 0, 3) and (i.day, i.hour, i.minute) == (21, 1, 33)
    assert ev["Maghrib"].estimated is None
    site = C.Site("Reykjavik", "", REYKJAVIK_JUNE.lat, REYKJAVIK_JUNE.lon, "")
    setup = C.Setup(18, 18, 0, 0, True, 10, 1010, H.HighLatRule())
    span = CivilDate(2026, 6, 12), CivilDate(2026, 7, 1)           # both edges: before and after the late sunsets
    fast = C.compute(site, setup, *span, eph, lambda _c: (0.0, "fixed"), None)
    slow = C.compute_daily(site, setup, *span, eph, lambda _c: (0.0, "fixed"), None)
    last = None
    for a, b in zip(fast, slow):
        tts = [a.events[n].t.tt for n in prayer.NAMES]
        assert tts == sorted(tts), a.date
        assert all(abs(a.events[n].t.tt - b.events[n].t.tt) * 86400 < 0.01 for n in prayer.NAMES), a.date
        assert last is None or 0.99 < a.events["Maghrib"].t.tt - last < 1.01     # one Maghrib a day, none twice
        last = a.events["Maghrib"].t.tt


def test_sunrise_before_local_midnight_belongs_to_the_day_after(eph):
    """The mirror case: on a clock 3 hours behind, the same Sun rises at 23:55 the evening before."""
    ev = _day(eph, REYKJAVIK_JUNE, 2026, 6, 20, -3.0, None)
    r = to_civil(ev["Sunrise"].time, -3.0)
    assert (r.day, r.hour, r.minute) == (19, 23, 55) and ev["Sunrise"].time.tt < ev["Dhuhr"].time.tt


@pytest.mark.parametrize("m,d", [(12, 5), (12, 21)])
def test_estimated_asr_uses_the_refracted_noon_shadow(eph, m, d):
    """Tromso in polar night, as at 45°N: Asr keeps the interval from Dhuhr that 45°N's own prayer times give."""
    trom, ref = Observer(69.65, 18.96, 0, 0, True, 10, 1010), Observer(45, 18.96, 0, 0, True, 10, 1010)
    a, b = _day(eph, trom, 2026, m, d, 1.0), _day(eph, ref, 2026, m, d, 1.0)
    for n in ("Asr I", "Asr II"):
        gap = [(x[n].time.tt - x["Dhuhr"].time.tt) * 86400 for x in (a, b)]
        assert a[n].estimated == "as_45" and abs(gap[0] - gap[1]) < 0.1


def test_precaution_and_isha_interval_reach_a_date_range(eph):
    """Added minutes and Isha as an interval move the times of a date range as they move a single day's, in both ways
    of computing it; the check still tests the Sun's sign (before the minutes)."""
    added = (("Dhuhr", 4.0), ("Isha", 2.0), ("Maghrib", 3.0))
    site = C.Site("Colombo", "", 6.9333, 79.8667, "")
    setup = C.Setup(15, 15, 7, 50, True, 27, 1010.13, None, 90.0, added)
    d = CivilDate(2026, 6, 26)
    ours = {e.name: e.time.tt for e in prayer.compute_prayers(eph.bodies(ts.utc(2026, 6, 26)), setup.observer(site),
                                                              CivilDate(2026, 6, 26, 12), 5.5, 15, 15, 90.0, dict(added))}
    for path in (C.compute, C.compute_daily):
        day = path(site, setup, d, d, eph, lambda _c: (5.5, "fixed"), 10, with_sun=True)[0]
        for n in prayer.NAMES:
            assert abs(day.events[n].t.tt - ours[n]) * 86400 < 0.01, (path.__name__, n)
            assert n == "Isha" or day.events[n].sun.passed, (path.__name__, n)
        assert day.events["Isha"].derived and day.events["Isha"].sun is None
