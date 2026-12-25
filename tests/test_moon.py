from src.moon import moon_for_night, sun_min_alt_for_night

TROMSO = (69.6492, 18.9553, "Europe/Oslo")
LONDON = (51.5074, -0.1278, "Europe/London")


def test_midnight_sun_in_tromso():
    assert sun_min_alt_for_night(*TROMSO, "2026-06-21") > 0


def test_london_winter_night_gets_fully_dark():
    assert sun_min_alt_for_night(*LONDON, "2026-12-21") < -18


def test_moon_values_are_fractions():
    illumination, fraction_up = moon_for_night(*LONDON, "2026-12-21")
    assert 0 <= illumination <= 1
    assert fraction_up in [h / 6 for h in range(7)]
