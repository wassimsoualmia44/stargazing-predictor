import pandas as pd

from src.db import get_connection, prepare_database
from src.moon import FIRST_NIGHT, LAST_NIGHT
from src.scoring import sky_score

NIGHT_HOURS = [21, 22, 23, 0, 1, 2]
WEATHER_COLUMNS = ["cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "relative_humidity",
                   "visibility_m", "wind_speed_kmh", "temperature_c", "dew_point_c",
                   "pressure_msl_hpa"]


def add_night_columns(df):
    """Add each row's local hour and the night it belongs to, using each place's own time zone."""
    utc = pd.to_datetime(df["time_utc"], utc=True)
    local = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for tz in df["timezone"].unique():
        rows = df["timezone"] == tz
        local[rows] = utc[rows].dt.tz_convert(tz).dt.tz_localize(None)
    df["local_hour"] = local.dt.hour
    # 01:00 on Thursday belongs to Wednesday night, so step back 12 hours before taking the date
    df["night_date"] = (local - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    return df


def nightly_averages(df, first=FIRST_NIGHT, last=LAST_NIGHT):
    """Average each weather column over the night hours, per place, night and source."""
    night = df[df["local_hour"].isin(NIGHT_HOURS)]
    night = night[(night["night_date"] >= first) & (night["night_date"] <= last)]
    return (night.groupby(["location_id", "night_date", "source"])[WEATHER_COLUMNS]
                 .mean()
                 .reset_index())


def build_features(conn):
    """Build one row per place and night: forecast inputs, Moon, Sun, Bortle and both scores."""
    weather = pd.read_sql("""
        SELECT w.*, l.timezone
        FROM weather_hourly AS w
        JOIN locations AS l ON l.location_id = w.location_id
    """, conn)
    nightly = nightly_averages(add_night_columns(weather))

    # put forecast and actual side by side: columns end in _fc or _act
    fc = nightly[nightly["source"] == "forecast"].drop(columns="source")
    act = nightly[nightly["source"] == "actual"].drop(columns="source")
    data = fc.merge(act, on=["location_id", "night_date"], suffixes=("_fc", "_act"))

    moon = pd.read_sql("SELECT * FROM moon_nightly", conn)
    places = pd.read_sql("SELECT location_id, bortle FROM locations", conn)
    data = data.merge(moon, on=["location_id", "night_date"]).merge(places, on="location_id")

    data["baseline_score"] = sky_score(
        data["cloud_cover_low_fc"], data["cloud_cover_mid_fc"], data["cloud_cover_high_fc"],
        data["illumination"], data["fraction_up"], data["bortle"], data["relative_humidity_fc"],
        data["sun_min_alt"])
    data["true_score"] = sky_score(
        data["cloud_cover_low_act"], data["cloud_cover_mid_act"], data["cloud_cover_high_act"],
        data["illumination"], data["fraction_up"], data["bortle"], data["relative_humidity_act"],
        data["sun_min_alt"])

    return pd.DataFrame({
        "location_id": data["location_id"],
        "night_date": data["night_date"],
        "month": pd.to_datetime(data["night_date"]).dt.month,
        "fc_cloud_low": data["cloud_cover_low_fc"],
        "fc_cloud_mid": data["cloud_cover_mid_fc"],
        "fc_cloud_high": data["cloud_cover_high_fc"],
        "fc_humidity": data["relative_humidity_fc"],
        "fc_visibility_m": data["visibility_m_fc"],
        "fc_wind_kmh": data["wind_speed_kmh_fc"],
        "fc_dew_spread_c": data["temperature_c_fc"] - data["dew_point_c_fc"],
        "fc_pressure_hpa": data["pressure_msl_hpa_fc"],
        "moon_illumination": data["illumination"],
        "moon_fraction_up": data["fraction_up"],
        "bortle": data["bortle"],
        "sun_min_alt": data["sun_min_alt"],
        "baseline_score": data["baseline_score"],
        "true_score": data["true_score"],
    })


if __name__ == "__main__":
    conn = get_connection()
    prepare_database(conn)          # adds the sun_min_alt column to older databases
    features = build_features(conn)
    conn.execute("DELETE FROM nightly_features")   # start fresh, but keep the table's rules
    features.to_sql("nightly_features", conn, if_exists="append", index=False)
    conn.commit()
    print(f"Saved {len(features)} nights")
    print(features[["baseline_score", "true_score"]].describe().round(2))
