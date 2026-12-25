import pandas as pd
import pytest

from src.scoring import sky_score, twilight_factor


def test_perfect_night_scores_ten():
    assert sky_score(0, 0, 0, 0, 0, 1, 50) == 10


def test_city_sky_keeps_a_third():
    assert sky_score(0, 0, 0, 0, 0, 9, 50) == pytest.approx(10 / 3)


def test_full_moon_up_all_night_takes_sixty_percent():
    assert sky_score(0, 0, 0, 1, 1, 1, 50) == pytest.approx(4)


def test_damp_air_costs_twenty_percent():
    assert sky_score(0, 0, 0, 0, 0, 1, 85) == pytest.approx(8)
    assert sky_score(0, 0, 0, 0, 0, 1, 84) == pytest.approx(10)


def test_score_stays_between_0_and_10():
    scores = sky_score(pd.Series([0, 100, 150]), 100, 100, 1, 1, 9, 100)
    assert (scores >= 0).all()
    assert (scores <= 10).all()


def test_twilight_goes_from_bright_to_fully_dark():
    assert twilight_factor(5) == 0        # midnight Sun
    assert twilight_factor(-6) == 0       # end of civil twilight: still bright
    assert twilight_factor(-12) == pytest.approx(0.5)
    assert twilight_factor(-18) == 1      # astronomical darkness
    assert twilight_factor(-60) == 1


def test_a_night_that_never_gets_dark_scores_zero():
    assert sky_score(0, 0, 0, 0, 0, 1, 50, sun_min_alt=2) == 0
    assert sky_score(0, 0, 0, 0, 0, 1, 50, sun_min_alt=-30) == 10
    assert sky_score(0, 0, 0, 0, 0, 1, 50) == 10   # no Sun given: treated as fully dark
