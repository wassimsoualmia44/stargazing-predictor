import pandas as pd

from src.predict import hourly_table, tonight_date, tonight_features
from src.train import FEATURES

PLACE = {"location_id": 3, "latitude": 55.232, "longitude": -2.617, "bortle": 3.0,
         "timezone": "Europe/London"}


def fake_hourly():
    """48 hours of a made-up forecast, shaped like Open-Meteo's answer."""
    times = pd.date_range("2026-12-13 00:00", periods=48, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    n = len(times)
    return {"time": times, "cloud_cover": [30] * n, "cloud_cover_low": [10] * n,
            "cloud_cover_mid": [20] * n, "cloud_cover_high": [40] * n,
            "relative_humidity_2m": [80] * n, "wind_speed_10m": [8] * n, "visibility": [24000] * n,
            "temperature_2m": [4] * n, "dew_point_2m": [1] * n, "pressure_msl": [1020] * n}


def test_live_features_match_training():
    features = tonight_features(hourly_table(fake_hourly(), PLACE), PLACE, "2026-12-13")
    assert len(features) == 1
    assert set(FEATURES) <= set(features.columns)
    assert features.loc[0, "fc_dew_spread_c"] == 3
    assert features.loc[0, "sun_min_alt"] < -18           # December night in Northumberland
    assert 0 <= features.loc[0, "baseline_score"] <= 10


def test_tonight_is_a_date():
    assert len(tonight_date("Europe/London")) == len("2026-12-13")
