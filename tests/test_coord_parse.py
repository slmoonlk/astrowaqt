"""Latitude / longitude input: decimal degrees and degrees-minutes-seconds."""
import pytest

from astrowaqt.core.formatting import parse_angle, parse_coords

DMS = 6 + 55 / 60 + 59.9 / 3600


@pytest.mark.parametrize("text,value", [
    ("6.9333", 6.9333), ("-6.9333", -6.9333), ("+6.9333", 6.9333), ("6,9333", 6.9333),
    ("6.9333° N", 6.9333), ("6.9333S", -6.9333), ("S 6.9333", -6.9333),
    ("6°55'59.9\"N", DMS), ("6° 55′ 59.9″ S", -DMS), ("6 55 59.9 N", DMS), ("6:55:59.9", DMS),
    ("-6 55 59.9", -DMS), ("6d55m59.9s", DMS), ("6d55m59.9sS", -DMS), ("6°55.998' N", 6.9333),
    ("90", 90.0), ("0°0'0\"", 0.0),
])
def test_latitude(text, value):
    assert parse_angle(text, "lat") == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("text,value", [
    ("79.8667", 79.8667), ("79°52'00\"E", 79 + 52 / 60), ("0 7 39.4 W", -(7 / 60 + 39.4 / 3600)),
    ("W 122.4194", -122.4194), ("180", 180.0),
])
def test_longitude(text, value):
    assert parse_angle(text, "lon") == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("text,kind", [
    ("", "lat"), ("abc", "lat"), ("91", "lat"), ("181", "lon"), ("6 60 0", "lat"), ("6 30 60", "lat"),
    ("6.5 30", "lat"), ("6.9 E", "lat"), ("79.8 N", "lon"), ("1 2 3 4", "lat"),
])
def test_rejected(text, kind):
    with pytest.raises(ValueError):
        parse_angle(text, kind)


@pytest.mark.parametrize("text,lat,lon", [
    ("6.9333, 79.8667", 6.9333, 79.8667), ("6.9333 79.8667", 6.9333, 79.8667), ("-33.86;151.2", -33.86, 151.2),
    ("6°55'59.9\"N 79°52'00\"E", DMS, 79 + 52 / 60), ("6 55 59.9 N, 79 52 0 E", DMS, 79 + 52 / 60),
    ("33 51 S 151 12 E", -(33 + 51 / 60), 151.2),
])
def test_coords(text, lat, lon):
    got = parse_coords(text)
    assert got[0] == pytest.approx(lat) and got[1] == pytest.approx(lon)


@pytest.mark.parametrize("text", ["Colombo", "Paris, France", "6.9"])
def test_coords_rejects_place_names(text):
    with pytest.raises(ValueError):
        parse_coords(text)
