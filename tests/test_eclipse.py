"""Eclipse search, contacts, Saros numbers and local circumstances (core/eclipse.py), checked against NASA's


Five Millennium Canons (Espenak & Meeus) and the eclipse pages at eclipse.gsfc.nasa.gov. NASA gives TD (= TT) times


and enlarges the Earth's shadow slightly differently from Skyfield's Danjon rule, hence the small tolerances."""


from __future__ import annotations





from functools import lru_cache





import pytest





from astrowaqt.config import paths


from astrowaqt.core import eclipse as E


from astrowaqt.core.ephemeris import EphemerisManager


from astrowaqt.core.observer import Observer


from astrowaqt.core.timescale import ts





EPH = EphemerisManager(paths.DATA_DIR)


COLOMBO = Observer(6.9333, 79.8667, 7, 50)


MINUTE = 1 / 1440








@lru_cache(maxsize=None)


def year(y: int) -> tuple:


    return tuple(E.eclipses_between(EPH, float(ts.utc(y, 1, 1).tt), float(ts.utc(y + 1, 1, 1).tt)))








def find(y: int, kind: str, month: int) -> E.Eclipse:


    return next(e for e in year(y) if e.kind == kind and ts.tt_jd(e.tt).utc[1] == month)








def tt(*args) -> float:


    return float(ts.tt(*args).tt)








def test_the_eclipses_of_2026_and_2027():


    got = [(e.kind, e.type) for e in year(2026) + year(2027)]


    assert got == [("solar", "annular"), ("lunar", "total"), ("solar", "total"), ("lunar", "partial"),


                   ("solar", "annular"), ("lunar", "penumbral"), ("lunar", "penumbral"), ("solar", "total"),


                   ("lunar", "penumbral")]








@pytest.mark.parametrize("y, m, kind, greatest_td, mag, gamma, dur_s, lat, lon, series", [


    (2026, 8, "total", (2026, 8, 12, 17, 47, 6), 1.0386, 0.8977, 138, 65.2, -25.2, 126),


    (2027, 8, "total", (2027, 8, 2, 10, 7, 50), 1.0790, 0.1421, 383, 25.5, 33.2, 136),


    (2026, 2, "annular", (2026, 2, 17, 12, 13, 6), 0.9630, -0.9743, 140, -64.7, 86.8, 121),


    (2023, 4, "hybrid", (2023, 4, 20, 4, 17, 56), 1.0132, -0.3952, 76, -9.6, 125.8, 129),


    (2025, 3, "partial", (2025, 3, 29, 10, 48, 36), 0.9376, 1.0405, None, 61.1, -77.1, 149),


])


def test_solar_eclipses_match_nasa(y, m, kind, greatest_td, mag, gamma, dur_s, lat, lon, series):


    e = find(y, "solar", m)


    assert e.type == kind and e.saros == series


    assert e.tt == pytest.approx(tt(*greatest_td), abs=1.5 * MINUTE)


    assert e.magnitude == pytest.approx(mag, abs=0.002)


    assert e.gamma == pytest.approx(gamma, abs=0.002)


    assert (e.duration_s is None) if dur_s is None else e.duration_s == pytest.approx(dur_s, abs=3)


    assert (e.lat, e.lon) == (pytest.approx(lat, abs=0.5), pytest.approx(lon, abs=0.5))


    assert [c.key for c in e.contacts] == (["P1", "MAX", "P4"] if kind == "partial" else list(E.SOLAR_KEYS))


    assert e.central == (kind != "partial")








def test_lunar_contacts_match_nasa():


    """Total lunar eclipse of 2026-03-03 (Saros 133): NASA's contacts in TD."""


    e = find(2026, "lunar", 3)


    assert e.type == "total" and e.saros == 133


    assert e.magnitude == pytest.approx(1.1507, abs=0.002)


    assert e.penumbral_magnitude == pytest.approx(2.1839, abs=0.01)


    assert e.gamma == pytest.approx(-0.3765, abs=0.002)


    nasa = {"P1": (8, 45, 35), "U1": (9, 51, 16), "U2": (11, 5, 47), "MAX": (11, 34, 52), "U3": (12, 4, 0),


            "U4": (13, 18, 28), "P4": (14, 24, 10)}


    for c in e.contacts:


        assert c.tt == pytest.approx(tt(2026, 3, 3, *nasa[c.key]), abs=1.5 * MINUTE), c.key


    assert e.duration_s == pytest.approx(58 * 60 + 13, abs=60)








@pytest.mark.parametrize("y, kind, m, series", [


    (2027, "lunar", 2, 143), (2027, "lunar", 7, 110), (2027, "lunar", 8, 148), (2028, "lunar", 1, 115),


    (2028, "lunar", 7, 120), (2028, "lunar", 12, 125), (2025, "lunar", 9, 128), (2023, "solar", 10, 134),


    (2025, "solar", 9, 154), (2028, "solar", 7, 146),


])


def test_saros_numbers(y, kind, m, series):


    assert find(y, kind, m).saros == series








def test_lunar_from_colombo():


    rises = E.local(EPH.bodies(ts.tt_jd(find(2026, "lunar", 3).tt)), COLOMBO, find(2026, "lunar", 3))


    assert rises.status == "part" and "rises" in rises.note


    assert rises.rise_tt == pytest.approx(float(ts.utc(2026, 3, 3, 12, 51).tt), abs=5 * MINUTE)   # 18:21 local


    assert rises.alt["MAX"] < 0 < rises.alt["U4"]


    whole = find(2028, "lunar", 12)


    assert E.local(EPH.bodies(ts.tt_jd(whole.tt)), COLOMBO, whole).status == "full"


    below = find(2026, "lunar", 8)


    assert E.local(EPH.bodies(ts.tt_jd(below.tt)), COLOMBO, below).status == "none"








def test_solar_from_colombo():


    e = find(2027, "solar", 8)


    lo = E.local(EPH.bodies(ts.tt_jd(e.tt)), COLOMBO, e)


    assert lo.status == "full" and set(lo.contacts) == {"C1", "MAX", "C4"}


    assert 0.55 < lo.magnitude < 0.65 and 0.45 < lo.obscuration < 0.6


    assert lo.contacts["C1"] < lo.contacts["MAX"] < lo.contacts["C4"]


    night = find(2026, "solar", 8)


    lo = E.local(EPH.bodies(ts.tt_jd(night.tt)), COLOMBO, night)


    assert lo.status == "none" and not lo.contacts and lo.magnitude is None








def test_tracks_follow_the_geometry():


    """At greatest eclipse the lunar track's Moon is nearest the shadow centre, and the solar track from the point of


    greatest eclipse has the Moon centred on the Sun (central eclipse) with the Moon larger (total)."""


    import numpy as np


    e = find(2026, "lunar", 3)


    grid = np.linspace(e.start_tt, e.end_tt, 61)


    tr = E.lunar_track(EPH.kernel_for(ts.tt_jd(e.tt)), EPH.bodies(ts.tt_jd(e.tt)), COLOMBO, grid)


    i = int(np.argmin(np.hypot(tr["dx"], tr["dy"])))


    assert abs(grid[i] - e.tt) < 4 * MINUTE


    assert np.hypot(tr["dx"][i], tr["dy"][i]) < tr["umb"][i] - tr["moon_r"][i]          # inside the umbra: total


    s = find(2027, "solar", 8)


    st = E.solar_track(EPH.bodies(ts.tt_jd(s.tt)), s.lat, s.lon, np.array([s.tt]))


    assert np.hypot(st["dx"][0], st["dy"][0]) < 0.01 and st["moon_r"][0] > st["sun_r"][0]


    sh = E.shadow_track(EPH.bodies(ts.tt_jd(s.tt)), np.array([s.tt]))


    assert sh["hit"][0] and sh["lat"][0] == pytest.approx(s.lat, abs=0.2)








def test_parallactic_angle_of_the_moon():


    """2030-06-16 partial lunar eclipse from Colombo (7° N): the Moon (declination about -23°) crosses the meridian


    south of the zenith, so north on it points to the zenith there (pa 0), leans left (pa < 0) while it is in the


    east and right (pa > 0) in the west, by tens of degrees at the ends of the eclipse."""


    import numpy as np


    e = find(2030, "lunar", 6)


    grid = np.linspace(e.start_tt, e.end_tt, 121)


    tr = E.lunar_track(EPH.kernel_for(ts.tt_jd(e.tt)), EPH.bodies(ts.tt_jd(e.tt)), COLOMBO, grid)


    east, west = tr["az"] < 175, tr["az"] > 185


    assert (tr["pa"][east] < 0).all() and (tr["pa"][west] > 0).all()


    assert abs(tr["pa"][np.argmin(np.abs(tr["az"] - 180))]) < 3


    assert tr["pa"][0] < -30 and tr["pa"][-1] > 30








def _width_km(n, s, lat, lon) -> float:


    """The path's width at the point of greatest eclipse: from the left edge's nearest point to the right edge."""


    import numpy as np





    def hav(a, b, c, d):


        a, b, c, d = map(np.radians, (a, b, c, d))


        return 2 * 6371 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c)


                                            * np.sin((d - b) / 2) ** 2))


    i = int(np.argmin(hav(n[0], n[1], lat, lon)))


    return float(hav(n[0][i], n[1][i], s[0], s[1]).min())
































@pytest.mark.parametrize("y, m, d, kind, umag, pmag", [


    (2015, 4, 4, "total", 1.0008, 2.0791),           # the century's shortest totality: Skyfield's own magnitude


    (2021, 5, 26, "total", 1.0095, 1.9540),          # (no aberration) called it partial


    (2021, 11, 19, "partial", 0.9742, 2.0827),


    (2025, 3, 14, "total", 1.1784, 2.2595),


    (2026, 3, 3, "total", 1.1507, 2.1839),


])


def test_lunar_magnitudes_match_nasa(y, m, d, kind, umag, pmag):


    """NASA's umbral and penumbral magnitudes; the type follows the umbral magnitude."""


    e = next(x for x in year(y) if x.kind == "lunar" and ts.tt_jd(x.tt).utc[1] == m)


    assert ts.tt_jd(e.tt).utc[2] == d and e.type == kind


    assert e.magnitude == pytest.approx(umag, abs=0.002)


    assert e.penumbral_magnitude == pytest.approx(pmag, abs=0.01)








@pytest.mark.parametrize("y, m, kind, gamma, mag, dur_s, series", [


    (1999, 8, "total", 0.5062, 1.0286, 143, 145), (2017, 8, "total", 0.4367, 1.0306, 160, 145),


    (2024, 4, "total", 0.3431, 1.0566, 268, 139), (2024, 10, "annular", -0.3509, 0.9326, 445, 144),


    (2013, 11, "hybrid", 0.3272, 1.0159, 100, 143), (2031, 11, "hybrid", 0.3078, 1.0106, 68, 143),


    (2014, 4, "annular", -1.0000, 0.9868, None, 148),   # non-central: NASA's Besselian magnitude, no duration


    (2043, 4, "total", 1.0031, 1.0095, None, 149),


    (2025, 9, "partial", -1.0651, 0.8550, None, 154),


])


def test_more_solar_eclipses_match_nasa(y, m, kind, gamma, mag, dur_s, series):


    e = find(y, "solar", m)


    assert (e.type, e.saros) == (kind, series)


    assert e.gamma == pytest.approx(gamma, abs=0.0015) and e.magnitude == pytest.approx(mag, abs=0.001)


    assert (e.duration_s is None) if dur_s is None else e.duration_s == pytest.approx(dur_s, abs=2)








def test_solar_types_2021_to_2030_match_nasa():


    """The decade's 22 solar eclipses by type (NASA: 8 partial, 7 annular, 6 total, 1 hybrid), in order."""


    got = [e.type[0].upper() for y in range(2021, 2031) for e in year(y) if e.kind == "solar"]


    assert "".join(got) == "ATPPHATAPPATATATPPPPAT"








def test_a_city_in_totality_and_a_sunset_eclipse():


    """2024-04-08: Dallas sees totality 18:40:43 to 18:44:35 UT (NASA); Lisbon sees only the start before sunset,


    so it is reported at its deepest seen, not at the greatest eclipse below the horizon."""


    e = find(2024, "solar", 4)


    b = EPH.bodies(ts.tt_jd(e.tt))


    dallas = E.local(b, Observer(32.7767, -96.797, 150, 2), e)


    assert dallas.contacts["C2"] == pytest.approx(tt(2024, 4, 8, 18, 41, 52.2), abs=2 / 86400)   # 18:40:43 UT


    assert (dallas.contacts["C3"] - dallas.contacts["C2"]) * 86400 == pytest.approx(232, abs=2)


    lisbon = E.local(b, Observer(38.71, -9.4, 0, 0, False), e)


    assert lisbon.status == "part" and lisbon.magnitude < 0.05 and "below the horizon" in lisbon.note


    assert "SEEN" in lisbon.contacts and lisbon.contacts["SEEN"] < lisbon.contacts["MAX"]








def test_non_central_names_and_lunar_umbral_visibility():


    """2043-04-09 total (non-central): its U1 / U4 are the umbra touching and leaving the Earth, not a central


    phase. 2026-08-28 partial lunar: the Moon is below Colombo's horizon from P1 on, so it is not seen there."""


    e = find(2043, "solar", 4)


    assert not e.central and E.contact_name(e, "U1") == "The umbra reaches the Earth"


    assert E.contact_name(find(2024, "solar", 4), "U1") == "Central eclipse begins"


    lunar = find(2026, "lunar", 8)


    lo = E.local(EPH.bodies(ts.tt_jd(lunar.tt)), COLOMBO, lunar)


    assert lo.status == "none" and lo.alt["P1"] < 0
















def test_obscuration():


    assert E._obscuration(2.0, 1.0, 1.0) == 0.0


    assert E._obscuration(0.0, 1.0, 1.1) == 1.0


    assert E._obscuration(0.0, 1.0, 0.9) == pytest.approx(0.81)


    assert 0.0 < E._obscuration(1.0, 1.0, 1.0) < 0.5








def test_lunation_numbers():


    """NASA's lunation numbers: the total solar eclipse of 2017-08-21 is lunation 218, of 2027-08-02 lunation 341;


    a lunar eclipse takes the lunation begun by the new moon before it."""


    assert E.lunation(find(2017, "solar", 8)) == 218


    assert E.lunation(find(2027, "solar", 8)) == 341


    assert E.lunation(find(2026, "lunar", 3)) == 323








def test_contact_points():


    """2027-08-02: greatest eclipse at NASA's 25.5 N, 33.2 E; P1 starts in the Atlantic, P4 ends in the Indian


    Ocean. 2026-03-03 (lunar): the Moon in the zenith near 7 N, its centre 0.36 deg from the shadow's at greatest."""


    e = find(2027, "solar", 8)


    pts = E.contact_points(EPH, e)


    assert pts["MAX"].lat == pytest.approx(25.5, abs=0.1) and pts["MAX"].lon == pytest.approx(33.2, abs=0.1)


    assert -60 < pts["P1"].lon < -10 and 60 < pts["P4"].lon < 100 and pts["P1"].pa is None


    m = E.contact_points(EPH, find(2026, "lunar", 3))


    assert m["MAX"].lat == pytest.approx(6.4, abs=0.5) and m["MAX"].axis == pytest.approx(0.36, abs=0.01)


    assert m["U1"].axis == pytest.approx(m["U4"].axis, abs=0.01) and 0 <= m["U1"].pa < 360
















def test_local_azimuths_and_position_angles():


    """Luxor, 2027-08-02 (total): the Sun in the south near noon, high; the contact points on opposite sides of


    the Sun at C1 and C4, and C2 / C3 opposite each other too."""


    e = find(2027, "solar", 8)


    lo = E.local(EPH.bodies(ts.tt_jd(e.tt)), Observer(25.6872, 32.6396, 80, 0), e)


    assert set(lo.contact_pa) >= {"C1", "C2", "MAX", "C3", "C4"} and 150 < lo.contact_az["MAX"] < 220


    turn = lambda a, b: abs((lo.contact_pa[a] - lo.contact_pa[b] + 180) % 360 - 180)    # noqa: E731


    assert turn("C1", "C4") > 120 and turn("C2", "C3") > 120


    assert set(lo.az) == {c.key for c in e.contacts}






def test_ephemeris_names():

    """The names the exports print for the JPL files."""

    from astrowaqt.core.ephemeris import kernel_name

    assert [kernel_name(n) for n in ("de442s.bsp", "de441_part-1.bsp", "DE440.bsp", "mine.bsp")] == [

        "DE442s", "DE441 part 1", "DE440", "mine"]

    assert EPH.name_for(ts.tt_jd(find(2027, "solar", 8).tt)).startswith("DE44")

