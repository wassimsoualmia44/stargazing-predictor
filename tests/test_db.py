import sqlite3

import pandas as pd

from src.db import add_missing_columns, create_tables, get_connection, load_locations, prepare_database
from src.ingest_weather import INSERT_SQL, to_rows

# What the actual-weather API sends back, cut down to two hours
FAKE_ACTUAL = {
    "time": ["2024-01-10T21:00", "2024-01-10T22:00"],
    "cloud_cover": [10, 20],
    "cloud_cover_low": [5, 10],
    "cloud_cover_mid": [0, 0],
    "cloud_cover_high": [5, 10],
    "relative_humidity_2m": [80, 82],
    "wind_speed_10m": [12.5, 11.0],
}


def make_db(tmp_path):
    """A fresh database in pytest's temporary folder, with two places in it."""
    csv_path = tmp_path / "locations.csv"
    pd.DataFrame({
        "name": ["Test Moor", "Test City"],
        "latitude": [55.0, 51.5],
        "longitude": [-2.5, -0.1],
        "bortle": [2, 8.5],
        "timezone": ["Europe/London", "Europe/London"],
    }).to_csv(csv_path, index=False)
    conn = get_connection(tmp_path / "test.db")
    create_tables(conn)
    load_locations(conn, csv_path)
    return conn


def columns(conn, table):
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def test_locations_are_loaded_once(tmp_path):
    conn = make_db(tmp_path)
    load_locations(conn, tmp_path / "locations.csv")   # a second time, on purpose
    assert conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0] == 2


def test_half_bortle_values_are_kept(tmp_path):
    conn = make_db(tmp_path)
    assert conn.execute("SELECT bortle FROM locations WHERE name = 'Test City'").fetchone()[0] == 8.5


def test_to_rows_leaves_missing_columns_empty():
    rows = to_rows(FAKE_ACTUAL, location_id=1, source="actual")
    assert len(rows) == 2
    assert rows[0][:4] == (1, "2024-01-10T21:00", "actual", 10)
    assert rows[0].count(None) == 4   # no visibility, temperature, dew point or pressure


def test_the_same_hour_is_never_saved_twice(tmp_path):
    conn = make_db(tmp_path)
    rows = to_rows(FAKE_ACTUAL, location_id=1, source="actual")
    conn.executemany(INSERT_SQL, rows)
    conn.executemany(INSERT_SQL, rows)   # like downloading the same hours again
    assert conn.execute("SELECT COUNT(*) FROM weather_hourly").fetchone()[0] == 2


def test_old_database_gets_the_new_columns(tmp_path):
    # A table made before features_json existed, like the database from Day 1
    conn = sqlite3.connect(tmp_path / "old.db")
    conn.execute("CREATE TABLE user_ratings (rating_id INTEGER PRIMARY KEY, rating INTEGER)")
    conn.execute("CREATE TABLE moon_nightly (location_id INTEGER, night_date TEXT)")
    conn.execute("CREATE TABLE nightly_features (location_id INTEGER, night_date TEXT)")
    add_missing_columns(conn)
    add_missing_columns(conn)   # running it again must not fail
    assert "features_json" in columns(conn, "user_ratings")
    assert "sun_min_alt" in columns(conn, "moon_nightly")
    assert "sun_min_alt" in columns(conn, "nightly_features")


def test_prepare_database_builds_everything(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                 # so data/locations.csv is the test's own file
    (tmp_path / "data").mkdir()
    pd.DataFrame({"name": ["Test Moor"], "latitude": [55.0], "longitude": [-2.5],
                  "bortle": [2], "timezone": ["Europe/London"]}).to_csv("data/locations.csv", index=False)
    conn = get_connection(tmp_path / "app.db")
    prepare_database(conn)
    prepare_database(conn)
    assert conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0] == 1
    assert "features_json" in columns(conn, "user_ratings")
