"""Civil clock scale: UTC from 1972 to the end of the Earth-rotation data, UT1 before and after."""
import random

import pytest

from astrowaqt.core.timescale import (CivilDate, civil_scale, day_bounds, jd, time_from_jd, to_civil, ts,
                                      utc_end_tt, utc_time)


def test_scale_by_era():
    assert civil_scale(utc_time(CivilDate(1971, 12, 31, 23, 59, 59))) == "UT1"
    assert civil_scale(utc_time(CivilDate(1972, 1, 1, 0, 0, 1))) == "UTC"
    assert civil_scale(utc_time(CivilDate(2026, 6, 21, 12))) == "UTC"
    assert civil_scale(utc_time(CivilDate(1900, 6, 21, 12))) == "UT1"
    assert civil_scale(utc_time(CivilDate(2149, 6, 21, 12))) == "UT1"
    assert civil_scale(ts.tt_jd(utc_end_tt() - 1)) == "UTC"
    assert civil_scale(ts.tt_jd(utc_end_tt() + 1)) == "UT1"


@pytest.mark.parametrize("year", [500, 1600, 1900, 1965, 2100])
def test_clock_is_ut1_outside_the_utc_era(year):
    """Local 12:00 at UTC+5:30 is exactly 06:30 UT1, however large ΔT is (it was ~1.5 h off in the year 500)."""
    t = utc_time(CivilDate(year, 6, 21, 12), 5.5)
    assert t.ut1 == pytest.approx(ts.ut1(year, 6, 21, 6, 30).ut1, abs=1e-9)
    assert jd(t) == pytest.approx(float(t.ut1), abs=1e-9)


def test_clock_is_utc_inside_the_era():
    t = utc_time(CivilDate(2026, 6, 21, 12), 5.5)
    assert t.tt == pytest.approx(ts.utc(2026, 6, 21, 6, 30).tt, abs=1e-9)


@pytest.mark.parametrize("c", [CivilDate(1971, 12, 31, 23, 59, 59), CivilDate(1972, 1, 1, 0, 0, 0)])
def test_switch_at_1972_is_below_one_second(c):
    t = utc_time(c, 0)
    assert abs(t.ut1 - ts.utc(c.year, c.month, c.day, c.hour, c.minute, c.second).ut1) * 86400 < 0.9


def test_switch_at_data_end_is_below_one_second():
    end = ts.tt_jd(utc_end_tt())
    y, mo, d, h, mi, s = end.utc
    as_utc = ts.utc(y, mo, d, h, mi, s)
    as_ut1 = ts.ut1(y, mo, d, h, mi, s)
    assert abs(as_utc.tt - as_ut1.tt) * 86400 < 0.9


def test_round_trips_in_every_era():
    """Local time -> instant -> local time is exact to the second (the clock truncates seconds)."""
    rnd = random.Random(7)
    for _ in range(1500):
        y = rnd.choice([rnd.randint(1, 1971), rnd.randint(1972, 2026), rnd.randint(2028, 2149)])
        m = rnd.randint(1, 12)
        if (y, m) == (1582, 10):
            continue                                       # 5-14 Oct 1582 do not exist
        c = CivilDate(y, m, rnd.randint(1, 28), rnd.randint(0, 23), rnd.randint(0, 59), rnd.randint(0, 59))
        off = rnd.choice([0, 5.5, -3.5, 12, -11, 5.75])
        b = to_civil(utc_time(c, off), off)
        assert (b.year, b.month, b.day, b.hour, b.minute, int(b.second)) == \
               (c.year, c.month, c.day, c.hour, c.minute, c.second), (c, off, b)


@pytest.mark.parametrize("c", [CivilDate(500, 6, 21, 12), CivilDate(1900, 6, 21, 0, 15), CivilDate(2026, 6, 21, 12),
                               CivilDate(2100, 1, 1, 23, 59, 59), CivilDate(1, 1, 1, 5, 30)])
def test_jd_round_trips(c):
    t = utc_time(c, 5.5)
    b = to_civil(time_from_jd(jd(t)), 5.5)
    assert (b.year, b.month, b.day, b.hour, b.minute) == (c.year, c.month, c.day, c.hour, c.minute)
    assert abs(b.second - c.second) < 0.01


@pytest.mark.parametrize("year", [500, 1900, 2026, 2100])
def test_local_day_is_24_hours_of_the_clock(year):
    t0, t1 = day_bounds(CivilDate(year, 6, 21), 5.5)
    assert to_civil(t0, 5.5) == CivilDate(year, 6, 21, 0, 0, 0.0)
    assert to_civil(t1, 5.5) == CivilDate(year, 6, 22, 0, 0, 0.0)
