import math

import ephem
import pandas as pd

from src.db import get_connection, prepare_database

FIRST_NIGHT, LAST_NIGHT = "2024-01-01", "2026-11-29"


def night_start_utc(tz, night_date):
    """21:00 local time on night_date, converted to UTC, because ephem works in UTC."""
    return pd.Timestamp(f"{night_date} 21:00").tz_localize(tz).tz_convert("UTC").tz_localize(None)


def make_observer(lat, lon):
    observer = ephem.Observer()
    observer.lat, observer.lon = str(lat), str(lon)
    return observer


def moon_for_night(lat, lon, tz, night_date):
    """Return (illumination, fraction_up) for one place and one night.

    illumination: how much of the Moon is lit, from 0 (new Moon) to 1 (full Moon).
    fraction_up: share of the six hours from 21:00 local time with the Moon above the horizon.
    """
    observer = make_observer(lat, lon)
    start = night_start_utc(tz, night_date)

    hours_up = 0
    for h in range(6):
        observer.date = (start + pd.Timedelta(hours=h)).to_pydatetime()
        if ephem.Moon(observer).alt > 0:
            hours_up += 1

    observer.date = (start + pd.Timedelta(hours=3)).to_pydatetime()   # around midnight
    illumination = ephem.Moon(observer).phase / 100
    return illumination, hours_up / 6


def sun_min_alt_for_night(lat, lon, tz, night_date):
    """Lowest altitude of the Sun (degrees) from 21:00 to 02:00 local time.

    -18 or lower means a fully dark sky. Above -6 the sky is still bright with twilight,
    which happens in summer in the far north (Abisko and Tromso get the midnight Sun).
    """
    observer = make_observer(lat, lon)
    start = night_start_utc(tz, night_date)
    altitudes = []
    for half_hour in range(11):              # 21:00, 21:30 ... 02:00
        observer.date = (start + pd.Timedelta(minutes=30 * half_hour)).to_pydatetime()
        altitudes.append(math.degrees(ephem.Sun(observer).alt))
    return min(altitudes)


if __name__ == "__main__":
    conn = get_connection()
    prepare_database(conn)          # adds the sun_min_alt column to older databases
    places = conn.execute(
        "SELECT location_id, name, latitude, longitude, timezone FROM locations").fetchall()
    nights = pd.date_range(FIRST_NIGHT, LAST_NIGHT).strftime("%Y-%m-%d")
    rows = []
    for location_id, name, lat, lon, tz in places:
        for night in nights:
            illumination, fraction_up = moon_for_night(lat, lon, tz, night)
            sun_min_alt = sun_min_alt_for_night(lat, lon, tz, night)
            rows.append((location_id, night, illumination, fraction_up, sun_min_alt))
        print(f"{name}: {len(nights)} nights done")
    conn.executemany(
        "INSERT OR REPLACE INTO moon_nightly "
        "(location_id, night_date, illumination, fraction_up, sun_min_alt) VALUES (?, ?, ?, ?, ?)",
        rows)
    conn.commit()
    print(f"Saved {len(rows)} rows")
