import pandas as pd
import requests

from src.features import add_night_columns, nightly_averages
from src.ingest_weather import FORECAST_VARIABLES, to_rows
from src.moon import moon_for_night, sun_min_alt_for_night
from src.scoring import sky_score

LIVE_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_COLUMNS = ["location_id", "time_utc", "source", "cloud_cover", "cloud_cover_low",
                  "cloud_cover_mid", "cloud_cover_high", "relative_humidity", "visibility_m",
                  "wind_speed_kmh", "temperature_c", "dew_point_c", "pressure_msl_hpa"]


def tonight_date(timezone):
    """The night to forecast: today's date at the place, or yesterday's until 03:00 (still that night)."""
    return (pd.Timestamp.now(tz=timezone) - pd.Timedelta(hours=3)).strftime("%Y-%m-%d")


def fetch_live_forecast(lat, lon):
    """Yesterday's, today's and tomorrow's hourly forecast for one place, times in UTC."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(FORECAST_VARIABLES),
        "forecast_days": 2,
        "past_days": 1,       # so a visitor at 01:00 still gets the start of their night
    }
    response = requests.get(LIVE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()["hourly"]


def hourly_table(hourly, place):
    """The live forecast in the same shape as weather_hourly, with local hour and night added."""
    df = pd.DataFrame(to_rows(hourly, place["location_id"], "forecast"), columns=HOURLY_COLUMNS)
    df["timezone"] = place["timezone"]
    return add_night_columns(df)


def tonight_features(hourly_df, place, night_date):
    """One row of model inputs for one place and night, built the same way as in training."""
    night = nightly_averages(hourly_df, first=night_date, last=night_date)
    if night.empty:
        raise ValueError(f"No forecast hours for the night of {night_date}")
    fc = night.iloc[0]
    lat, lon, tz = place["latitude"], place["longitude"], place["timezone"]
    illumination, fraction_up = moon_for_night(lat, lon, tz, night_date)
    sun_min_alt = sun_min_alt_for_night(lat, lon, tz, night_date)
    return pd.DataFrame([{
        "fc_cloud_low": fc["cloud_cover_low"],
        "fc_cloud_mid": fc["cloud_cover_mid"],
        "fc_cloud_high": fc["cloud_cover_high"],
        "fc_humidity": fc["relative_humidity"],
        "fc_visibility_m": fc["visibility_m"],
        "fc_wind_kmh": fc["wind_speed_kmh"],
        "fc_dew_spread_c": fc["temperature_c"] - fc["dew_point_c"],
        "fc_pressure_hpa": fc["pressure_msl_hpa"],
        "moon_illumination": illumination,
        "moon_fraction_up": fraction_up,
        "bortle": place["bortle"],
        "sun_min_alt": sun_min_alt,
        "latitude": lat,
        "longitude": lon,
        "month": int(night_date[5:7]),
        "baseline_score": float(sky_score(fc["cloud_cover_low"], fc["cloud_cover_mid"],
                                          fc["cloud_cover_high"], illumination, fraction_up,
                                          place["bortle"], fc["relative_humidity"], sun_min_alt)),
    }])
