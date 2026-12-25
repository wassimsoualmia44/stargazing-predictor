import pandas as pd

from src.features import WEATHER_COLUMNS, add_night_columns, nightly_averages


def make_weather(times_utc, timezone, cloud_low):
    """A tiny hand-made weather table: one place, forecast rows, the times and low cloud you choose."""
    df = pd.DataFrame({"time_utc": times_utc, "timezone": timezone, "cloud_cover_low": cloud_low})
    df["location_id"] = 1
    df["source"] = "forecast"
    for column in WEATHER_COLUMNS:
        if column not in df:
            df[column] = 0.0
    return df


def test_london_summer_time():
    # 20:00 UTC in July is 21:00 in London, and 01:00 UTC is 02:00 the next morning
    df = add_night_columns(make_weather(["2024-07-10T20:00", "2024-07-11T01:00"], "Europe/London", [0, 0]))
    assert df["local_hour"].tolist() == [21, 2]
    assert df["night_date"].tolist() == ["2024-07-10", "2024-07-10"]


def test_algiers_is_one_hour_ahead_all_year():
    df = add_night_columns(make_weather(["2024-01-10T20:00", "2024-07-10T20:00"], "Africa/Algiers", [0, 0]))
    assert df["local_hour"].tolist() == [21, 21]


def test_only_night_hours_are_averaged():
    # London in January: local time is UTC. 20:00 is too early; 21:00 and 22:00 count.
    times = ["2024-01-10T20:00", "2024-01-10T21:00", "2024-01-10T22:00"]
    nightly = nightly_averages(add_night_columns(make_weather(times, "Europe/London", [100, 0, 50])))
    assert len(nightly) == 1
    assert nightly.loc[0, "night_date"] == "2024-01-10"
    assert nightly.loc[0, "cloud_cover_low"] == 25
