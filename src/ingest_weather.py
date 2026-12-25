import time

import requests

from src.db import get_connection

FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
ACTUAL_URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2024-01-01", "2026-11-30"

# What actually happened
ACTUAL_VARIABLES = ["cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
                    "relative_humidity_2m", "wind_speed_10m"]
# What the forecast said
FORECAST_VARIABLES = ACTUAL_VARIABLES + ["visibility", "temperature_2m", "dew_point_2m",
                                         "pressure_msl"]

INSERT_SQL = """
INSERT OR IGNORE INTO weather_hourly
    (location_id, time_utc, source, cloud_cover, cloud_cover_low, cloud_cover_mid,
     cloud_cover_high, relative_humidity, visibility_m, wind_speed_kmh,
     temperature_c, dew_point_c, pressure_msl_hpa)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def fetch_hourly(url, lat, lon, start, end, variables):
    """Download hourly weather for one place and return Open-Meteo's 'hourly' dict."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(variables),
    }
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()      # stop with a clear error if the API said no
    return response.json()["hourly"]


def to_rows(hourly, location_id, source):
    """Turn Open-Meteo's dict of lists into one tuple per hour, ready for executemany."""
    n = len(hourly["time"])
    empty = [None] * n               # for columns the actual-weather API doesn't have
    visibility = hourly.get("visibility", empty)
    temperature = hourly.get("temperature_2m", empty)
    dew_point = hourly.get("dew_point_2m", empty)
    pressure = hourly.get("pressure_msl", empty)
    return [
        (location_id, hourly["time"][i], source,
         hourly["cloud_cover"][i], hourly["cloud_cover_low"][i],
         hourly["cloud_cover_mid"][i], hourly["cloud_cover_high"][i],
         hourly["relative_humidity_2m"][i], visibility[i], hourly["wind_speed_10m"][i],
         temperature[i], dew_point[i], pressure[i])
        for i in range(n)
    ]


if __name__ == "__main__":
    conn = get_connection()
    places = conn.execute("SELECT location_id, name, latitude, longitude FROM locations").fetchall()
    jobs = [("forecast", FORECAST_URL, FORECAST_VARIABLES),
            ("actual", ACTUAL_URL, ACTUAL_VARIABLES)]
    for location_id, name, lat, lon in places:
        for source, url, variables in jobs:
            hourly = fetch_hourly(url, lat, lon, START, END, variables)
            rows = to_rows(hourly, location_id, source)
            conn.executemany(INSERT_SQL, rows)
            conn.commit()
            print(f"{name} ({source}): {len(rows)} rows")
            time.sleep(10)   # under Open-Meteo's per-minute limit