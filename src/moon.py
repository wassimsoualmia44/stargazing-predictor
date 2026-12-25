import ephem
import pandas as pd

from src.db import get_connection

FIRST_NIGHT, LAST_NIGHT = "2024-01-01", "2026-11-29"


def moon_for_night(lat, lon, tz, night_date):
    """Return (illumination, fraction_up) for one place and one night.

    illumination: how much of the Moon is lit, from 0 (new Moon) to 1 (full Moon).
    fraction_up: share of the six hours from 21:00 local time with the Moon above the horizon.
    """
    observer = ephem.Observer()
    observer.lat, observer.lon = str(lat), str(lon)

    # 21:00 local time, converted to UTC, because ephem works in UTC
    start = pd.Timestamp(f"{night_date} 21:00").tz_localize(tz).tz_convert("UTC").tz_localize(None)

    hours_up = 0
    for h in range(6):
        observer.date = (start + pd.Timedelta(hours=h)).to_pydatetime()
        if ephem.Moon(observer).alt > 0:
            hours_up += 1

    observer.date = (start + pd.Timedelta(hours=3)).to_pydatetime()   # around midnight
    illumination = ephem.Moon(observer).phase / 100
    return illumination, hours_up / 6


if __name__ == "__main__":
    conn = get_connection()
    places = conn.execute(
        "SELECT location_id, name, latitude, longitude, timezone FROM locations").fetchall()
    nights = pd.date_range(FIRST_NIGHT, LAST_NIGHT).strftime("%Y-%m-%d")
    rows = []
    for location_id, name, lat, lon, tz in places:
        for night in nights:
            illumination, fraction_up = moon_for_night(lat, lon, tz, night)
            rows.append((location_id, night, illumination, fraction_up))
        print(f"{name}: {len(nights)} nights done")
    conn.executemany("INSERT OR REPLACE INTO moon_nightly VALUES (?, ?, ?, ?)", rows)
    conn.commit()
    print(f"Saved {len(rows)} rows")