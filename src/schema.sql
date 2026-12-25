CREATE TABLE IF NOT EXISTS locations (
    location_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL UNIQUE,
    latitude      REAL NOT NULL,
    longitude     REAL NOT NULL,
    bortle        REAL NOT NULL CHECK (bortle BETWEEN 1 AND 9),
    timezone      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS weather_hourly (
    location_id        INTEGER NOT NULL REFERENCES locations(location_id),
    time_utc           TEXT NOT NULL,
    source             TEXT NOT NULL CHECK (source IN ('forecast', 'actual')),
    cloud_cover        REAL,
    cloud_cover_low    REAL,
    cloud_cover_mid    REAL,
    cloud_cover_high   REAL,
    relative_humidity  REAL,
    visibility_m       REAL,
    wind_speed_kmh     REAL,
    temperature_c      REAL,
    dew_point_c        REAL,
    pressure_msl_hpa   REAL,
    UNIQUE (location_id, time_utc, source)
);

CREATE TABLE IF NOT EXISTS moon_nightly (
    location_id     INTEGER NOT NULL REFERENCES locations(location_id),
    night_date      TEXT NOT NULL,
    illumination    REAL NOT NULL,
    fraction_up     REAL NOT NULL,
    sun_min_alt     REAL,                  -- lowest Sun altitude 21:00-02:00, degrees (-18 or lower = fully dark)
    PRIMARY KEY (location_id, night_date)
);

CREATE TABLE IF NOT EXISTS nightly_features (
    location_id        INTEGER NOT NULL REFERENCES locations(location_id),
    night_date         TEXT NOT NULL,
    month              INTEGER,
    fc_cloud_low       REAL,
    fc_cloud_mid       REAL,
    fc_cloud_high      REAL,
    fc_humidity        REAL,
    fc_visibility_m    REAL,
    fc_wind_kmh        REAL,
    fc_dew_spread_c    REAL,
    fc_pressure_hpa    REAL,
    moon_illumination  REAL,
    moon_fraction_up   REAL,
    bortle             REAL,
    sun_min_alt        REAL,
    baseline_score     REAL,
    true_score         REAL,
    PRIMARY KEY (location_id, night_date)
);

CREATE TABLE IF NOT EXISTS user_ratings (
    rating_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    location_id      INTEGER NOT NULL REFERENCES locations(location_id),
    night_date       TEXT NOT NULL,
    rating           INTEGER NOT NULL CHECK (rating BETWEEN 0 AND 10),
    predicted_score  REAL,
    comment          TEXT,
    created_at       TEXT DEFAULT CURRENT_TIMESTAMP,
    features_json    TEXT                  -- the exact inputs the model saw, saved for retraining
);