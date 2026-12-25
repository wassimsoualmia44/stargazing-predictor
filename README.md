# Stargazing predictor

A web app that scores tonight's sky from 0 to 10 for 15 places in 5 countries, from the weather forecast, the Moon, the Sun and light pollution. A machine learning model trained on 15,960 past nights corrects the forecast's usual mistakes: its average error is 17% smaller than the plain formula's (0.239 points instead of 0.288).

**Live app:** add the link here after deploying

Python, SQLite, pandas, scikit-learn, ephem, Streamlit, pytest, GitHub Actions.

## Results

Every model is scored on nights it never saw. The models are compared on January to May 2026 (validation), and the chosen one is checked once on June to November 2026 (test).

| Model | Validation MAE | Test MAE |
|---|---|---|
| Formula on the forecast (the baseline) | 0.352 | 0.288 |
| Random forest | 0.287 | 0.265 |
| Gradient boosting | 0.270 | 0.251 |
| **Formula plus a learned correction (chosen)** | **0.255** | **0.239** |

MAE is the mean absolute error: how many score points the prediction is off by, on average.

![Error per place](reports/figures/error_by_place.png)

The model helps most where the forecast is often wrong, like Algiers, Ghardaia and Bath. At Ghat, Finse, Oslo and Stockholm the formula was already almost perfect, and the model's small corrections make it slightly worse.

![Score by month](reports/figures/score_by_month.png)

![Which inputs matter](reports/figures/feature_importance.png)

## How it works

1. **Data.** Hourly weather for 15 places from 1 January 2024 to 30 November 2026, from two Open-Meteo APIs: what the forecast said ([Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api)) and what actually happened ([Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)). That's 766,800 rows in a SQLite database.
2. **Nights.** A night is 21:00 to 02:00 in each place's own time zone. The weather is averaged over those six hours.
3. **Moon and Sun.** For every place and night, [PyEphem](https://rhodesmill.org/pyephem/) works out how much of the Moon is lit, how long it's above the horizon, and how far below the horizon the Sun gets. In late June the Sun only gets about 6° below the horizon at Oslo, and it doesn't set at all at Abisko and Tromso.
4. **Score formula.**
   - clear sky = 1 - (0.5 × low cloud + 0.3 × mid cloud + 0.2 × high cloud) / 100
   - moon = 1 - 0.6 × Moon lit × Moon up
   - darkness = 1 - (Bortle - 1) / 12
   - haze = 0.8 if humidity is 85% or more, else 1
   - twilight = 0 if the Sun stays above -6°, 1 if it gets below -18°, a straight line in between
   - score = 10 × clear sky × moon × darkness × haze × twilight
5. **Label and baseline.** The "true" score is the formula on what the weather actually did. The baseline is the formula on the forecast. The model's job is to get closer to the true score than the baseline does.
6. **Model.** The chosen model starts from the baseline score and adds a correction learned by gradient boosting from 16 inputs (the forecast, Moon, Sun, Bortle, latitude, longitude and month). It learns patterns like "at this place, in this kind of weather, the forecast is usually too pessimistic". Weather services correct their raw forecasts in a similar way.
7. **App.** The Streamlit app gets the live forecast from Open-Meteo, builds the same 16 inputs, and shows the score, the Moon, the darkness and the cloud through the night. Visitors can rate the real sky, and `src/retrain.py` can add those ratings to the training data.

## Project layout

```
data/locations.csv        the 15 places, with Bortle values and time zones
src/schema.sql            the 5 database tables
src/db.py                 opens the database and creates or upgrades the tables
src/ingest_weather.py     downloads the hourly weather (forecast and actual)
src/moon.py               Moon and Sun for every place and night
src/scoring.py            the score formula
src/features.py           builds one row per place and night
src/model.py              the "formula plus correction" model
src/train.py              compares the models and saves the best one
src/tune.py               grid search over the model's settings
src/predict.py            builds tonight's inputs from the live forecast
src/retrain.py            retrains with ratings from the app
src/charts.py             draws the charts in reports/figures
streamlit_app.py          the web app
models/                   the trained model and its scores
tests/                    29 tests, run by GitHub Actions on every push
```

## Run it yourself

Commands for Windows PowerShell, from the project folder:

```
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt pytest
py -m src.db                 # creates stargazing.db and the 15 places
py -m src.ingest_weather     # downloads 766,800 hours of weather (takes a while)
py -m src.moon               # Moon and Sun for 15,960 nights
py -m src.features           # one row per place and night
py -m src.train              # trains and saves models/model.joblib
py -m src.charts             # redraws the charts
py -m pytest                 # runs the tests
py -m streamlit run streamlit_app.py
```

The database (about 85 MB) isn't on GitHub. The scripts rebuild it. The app doesn't need it: on its own it only needs `data/locations.csv` and `models/model.joblib`.

## Limitations

- The true score comes from the same formula, so the model learns where the forecast goes wrong. It can't tell whether the formula itself matches what people see. Only real ratings can test that, which is why the app asks for them.
- The Historical Forecast API joins up the first hours of each forecast run, so these "forecasts" are only a few hours old. A forecast made a day ahead is less accurate, so real errors will be bigger. The next step is Open-Meteo's Previous Model Runs API, which keeps day-ahead forecasts.
- At Ghat the forecast and the actual weather are identical for every hour, so the formula's error there is 0 by construction. Both APIs seem to use the same weather model for the central Sahara.
- Roque de los Muchachos on La Palma has the biggest error by far. It's an observatory 2,400 m up, usually above the clouds. Weather models with a coarse grid probably mix the mountain top with the clouds over the sea around it, so the forecast and the "actual" data disagree a lot.
- Visibility is missing for 59% of forecast hours in Sweden and Norway. Gradient boosting handles the gaps without filling them in.
- The Bortle values were read by hand from lightpollutionmap.info, taking the middle of the range it gives.
- The cloud weights (0.5, 0.3, 0.2) are a choice. Ściężor (2020) supports the order, low cloud mattering most, but not the exact numbers.
- Tuning the model with `src/tune.py` (8 settings, 4 time-ordered folds) lowered the error by only 0.005, so `src/train.py` keeps the default settings.

## Sources

- Bortle, J. E. (2001). [Introducing the Bortle Dark-Sky Scale](https://www.skyandtelescope.com/wp-content/uploads/BortleDarkSkyScale.pdf). Sky & Telescope. Also explained at [handprint.com](https://www.handprint.com/ASTRO/bortle.html).
- Ściężor, T. (2020). The impact of clouds on the brightness of the night sky. Journal of Quantitative Spectroscopy and Radiative Transfer, 247, 106962.
- [Open-Meteo](https://open-meteo.com/) weather APIs.
- [Light pollution map](https://www.lightpollutionmap.info/).
