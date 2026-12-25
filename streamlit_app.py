import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.db import get_connection, prepare_database
from src.features import NIGHT_HOURS
from src.predict import fetch_live_forecast, hourly_table, tonight_date, tonight_features
from src.scoring import twilight_factor
from src.train import FEATURES, METRICS_PATH, MODEL_PATH

st.set_page_config(page_title="Stargazing tonight", page_icon="✨")


@st.cache_resource
def load_model():
    """Load the trained model once, and share it between every visitor."""
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=3600)
def get_forecast(lat, lon):
    """Ask Open-Meteo at most once an hour per place."""
    return fetch_live_forecast(lat, lon)


@st.cache_resource
def setup_database():
    """Runs once per server start. On Streamlit Cloud this builds a small fresh database."""
    prepare_database(get_connection())


@st.cache_data
def load_places():
    return pd.read_sql("SELECT * FROM locations ORDER BY name", get_connection())


def darkness_text(sun_min_alt):
    if sun_min_alt > 0:
        return "Midnight Sun: the Sun doesn't set tonight, so no stars."
    if twilight_factor(sun_min_alt) == 0:
        return f"The Sun only gets {-sun_min_alt:.0f}° below the horizon, so the sky stays bright with twilight."
    if twilight_factor(sun_min_alt) < 1:
        return f"The Sun gets {-sun_min_alt:.0f}° below the horizon. Some twilight is left; full darkness needs 18°."
    return f"The Sun gets {-sun_min_alt:.0f}° below the horizon, so the sky gets fully dark."


st.title("Stargazing tonight")
st.write("A 0 to 10 score for tonight's sky, from the weather forecast, the Moon, "
         "the Sun and light pollution.")
setup_database()
places = load_places()
name = st.selectbox("Where are you going?", places["name"])
place = places[places["name"] == name].iloc[0]
night_date = tonight_date(place["timezone"])

try:
    hourly = hourly_table(get_forecast(place["latitude"], place["longitude"]), place)
    features = tonight_features(hourly, place, night_date)
except Exception as error:   # no internet, or Open-Meteo is down
    st.error(f"Couldn't get tonight's forecast right now ({error}). Try again in a few minutes.")
    st.stop()

model = load_model()
score = float(model.predict(features[FEATURES])[0])
f = features.iloc[0]

st.metric(f"Sky score for the night of {night_date}", f"{score:.1f} / 10")
st.caption(f"The plain formula alone says {f['baseline_score']:.1f}. The model corrects it "
           "using what it learned from two and a half years of past forecasts.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Low cloud", f"{f['fc_cloud_low']:.0f}%")
col2.metric("Moon lit", f"{f['moon_illumination']:.0%}",
            f"up {f['moon_fraction_up']:.0%} of the night", delta_color="off")
col3.metric("Bortle", f"{f['bortle']:.1f}")
col4.metric("Humidity", f"{f['fc_humidity']:.0f}%")
st.write(darkness_text(f["sun_min_alt"]))

night = hourly[(hourly["night_date"] == night_date) & hourly["local_hour"].isin(NIGHT_HOURS)].copy()
night["local time"] = (pd.to_datetime(night["time_utc"], utc=True)
                       .dt.tz_convert(place["timezone"]).dt.tz_localize(None))
night = night.rename(columns={"cloud_cover_low": "low cloud", "cloud_cover_mid": "mid cloud",
                              "cloud_cover_high": "high cloud"})
st.subheader("Cloud through the night (%)")
st.line_chart(night, x="local time", y=["low cloud", "mid cloud", "high cloud"])

with st.form("rating"):
    st.write("Went out tonight? Tell me how it really was.")
    rating = st.slider("Your rating", 0, 10, 5)
    comment = st.text_input("Comment (optional)")
    sent = st.form_submit_button("Save my rating")

if sent:
    conn = get_connection()
    conn.execute(
        "INSERT INTO user_ratings (location_id, night_date, rating, predicted_score, comment, features_json) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (int(place["location_id"]), night_date, rating, score, comment or None,
         features[FEATURES].to_json(orient="records")),
    )
    conn.commit()
    st.success("Thanks! Your rating is saved.")

with st.expander("How good is this score?"):
    if Path(METRICS_PATH).exists():
        metrics = json.loads(Path(METRICS_PATH).read_text())
        model_mae = metrics["models"][metrics["best_model"]]["test_mae"]
        st.write(f"On {metrics['test_nights']:,} test nights (June to November 2026) the model's score "
                 f"was off by {model_mae:.2f} points on average. The plain formula was off by "
                 f"{metrics['baseline_test_mae']:.2f}.")
    st.write("The 'true' score is the same formula applied to what the weather actually did, "
             "so the model learns where forecasts tend to go wrong. Real ratings from the form "
             "above are the next step for checking the formula itself.")

with st.sidebar:
    st.write("Ratings saved on this server")
    ratings = pd.read_sql("SELECT * FROM user_ratings", get_connection())
    st.write(f"{len(ratings)} so far")
    st.download_button("Download ratings (CSV)", ratings.to_csv(index=False),
                       file_name="app_ratings.csv", mime="text/csv")
