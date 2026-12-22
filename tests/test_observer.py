"""The observer's horizon (core.observer): geometric dip, terrestrial refraction and astronomical refraction; and
the refracted noon shadow of the Asr rule."""
import math

import pytest

from astrowaqt.core import observer as O
from astrowaqt.core.observer import Observer

# Amman, a raised place: 32°01'13" N, 35°49'46" E, 1100 m, 15 °C, 891 mb
AMMAN = Observer(32 + 1 / 60 + 13 / 3600, 35 + 49 / 60 + 46 / 3600, 1100, 1100, True, 15, 891)


def test_no_terrestrial_refraction_at_sea_level():
    o = Observer(6.93, 79.87, 0, 0, True, 10, 1010)
    assert o.dip_deg == 0.0 and o.terrestrial_deg == 0.0
    assert o.horizon_deg == -o.refraction_deg


def test_horizon_from_1100_m():
    """From 1100 m the geometric dip is 63.9', the light's bending on its way from the horizon adds 6.2' (k = 0.17),
    and the horizon is their sum with the astronomical refraction."""
    assert AMMAN.dip_deg * 60 == pytest.approx(63.88, abs=0.01)
    assert AMMAN.terrestrial_deg == pytest.approx(AMMAN.dip_deg * (1 / math.sqrt(1 - O.TERRESTRIAL_K) - 1))
    assert AMMAN.terrestrial_deg * 60 == pytest.approx(6.24, abs=0.01)
    assert AMMAN.horizon_deg == pytest.approx(-(AMMAN.refraction_deg + AMMAN.dip_deg + AMMAN.terrestrial_deg))


def test_asr_noon_shadow_is_refracted():
    """Both Asr shadows come from the Sun seen through the air: the noon shadow from the refracted noon altitude
    (shorter than the geometric tan|φ − δ|, by most where the noon Sun is low)."""
    from astrowaqt.core import prayer as PR
    lat, dec = 51.5, -23.4                                   # London at the winter solstice: noon Sun 15.1° up
    geo = math.tan(math.radians(abs(lat - dec)))
    assert PR.noon_shadow(lat, dec) == pytest.approx(geo)
    seen = PR.noon_shadow(lat, dec, 10, 1010)
    assert seen < geo and (geo - seen) / geo > 0.003
    assert PR.asr_altitude(lat, dec, 1, 10, 1010) == pytest.approx(math.degrees(math.atan(1 / (1 + seen))))
