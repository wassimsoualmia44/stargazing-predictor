import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

from src.db import get_connection
from src.model import FormulaPlusCorrection

# Three slices of time, like homework, a mock exam and the real exam:
#   2024-01-01 to 2025-12-31  train the candidate models
#   2026-01-01 to 2026-05-31  "validation": pick the best candidate (the mock exam)
#   2026-06-01 to 2026-11-29  "test": score the chosen model once, at the very end
VALID_START = "2026-01-01"
TEST_START = "2026-06-01"

FEATURES = ["fc_cloud_low", "fc_cloud_mid", "fc_cloud_high", "fc_humidity", "fc_visibility_m",
            "fc_wind_kmh", "fc_dew_spread_c", "fc_pressure_hpa", "moon_illumination",
            "moon_fraction_up", "bortle", "sun_min_alt", "latitude", "longitude", "month",
            "baseline_score"]
TARGET = "true_score"
MODEL_PATH = Path("models/model.joblib")
METRICS_PATH = Path("models/metrics.json")


def candidate_models():
    """The models to compare, untrained. A new copy every time this is called."""
    return {
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                               n_jobs=-1, random_state=42),
        "gradient_boosting": HistGradientBoostingRegressor(random_state=42),
        "formula_plus_correction": FormulaPlusCorrection(
            HistGradientBoostingRegressor(random_state=42)),
    }


def load_data(conn):
    """Every night in the training table, with its place's name and position, oldest first."""
    return pd.read_sql(
        "SELECT f.*, l.name, l.latitude, l.longitude "
        "FROM nightly_features AS f JOIN locations AS l ON l.location_id = f.location_id "
        "ORDER BY f.night_date, f.location_id", conn)


def split_by_date(df, start=TEST_START):
    """Nights before `start` go in the first part, nights from `start` onwards in the second."""
    before = df[df["night_date"] < start]
    after = df[df["night_date"] >= start]
    return before, after


def model_mae(model, data):
    """Mean absolute error of a trained model on some nights."""
    return mean_absolute_error(data[TARGET], model.predict(data[FEATURES]))


def mae_by_place(model, data):
    """Average error per place, for the formula alone and for the model."""
    errors = pd.DataFrame({
        "place": data["name"],
        "formula": (data[TARGET] - data["baseline_score"]).abs(),
        "model": (data[TARGET] - model.predict(data[FEATURES])).abs(),
    })
    return errors.groupby("place").mean().round(3).sort_values("formula")


if __name__ == "__main__":
    df = load_data(get_connection())
    train, test = split_by_date(df, TEST_START)
    fit_part, valid = split_by_date(train, VALID_START)
    print(f"Train:      {len(fit_part)} nights, {fit_part['night_date'].min()} to {fit_part['night_date'].max()}")
    print(f"Validation: {len(valid)} nights, {valid['night_date'].min()} to {valid['night_date'].max()}")
    print(f"Test:       {len(test)} nights, {test['night_date'].min()} to {test['night_date'].max()}")

    baseline_valid = mean_absolute_error(valid[TARGET], valid["baseline_score"])
    baseline_test = mean_absolute_error(test[TARGET], test["baseline_score"])
    print(f"\nBaseline (the formula on the forecast): validation MAE {baseline_valid:.3f}, "
          f"test MAE {baseline_test:.3f}")

    # Step 1: the mock exam. Train each candidate on 2024-2025, compare them on Jan-May 2026.
    results = {}
    for name, model in candidate_models().items():
        model.fit(fit_part[FEATURES], fit_part[TARGET])
        results[name] = {"valid_mae": model_mae(model, valid)}
        print(f"{name}: validation MAE {results[name]['valid_mae']:.3f}")
    best_name = min(results, key=lambda name: results[name]["valid_mae"])
    print(f"\nBest on validation: {best_name}")

    # Step 2: retrain every candidate on all nights before June 2026, then the real exam.
    # Only the best one is saved; the others' test scores are just for the results table.
    for name, model in candidate_models().items():
        model.fit(train[FEATURES], train[TARGET])
        results[name]["train_mae"] = model_mae(model, train)
        results[name]["test_mae"] = model_mae(model, test)
        if name == best_name:
            best_model = model
    best_test = results[best_name]["test_mae"]
    print(f"Test MAE: {best_name} {best_test:.3f} vs baseline {baseline_test:.3f} "
          f"({1 - best_test / baseline_test:.0%} smaller error)")

    by_place = mae_by_place(best_model, test)
    print("\nTest MAE per place:")
    print(by_place.to_string())

    importance = permutation_importance(best_model, test[FEATURES], test[TARGET],
                                        scoring="neg_mean_absolute_error",
                                        n_repeats=5, random_state=42)
    ranking = pd.Series(importance.importances_mean, index=FEATURES).sort_values(ascending=False)
    print("\nHow much the test MAE gets worse when each input is shuffled:")
    print(ranking.round(3).to_string())

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_PATH, compress=3)
    metrics = {
        "best_model": best_name,
        "features": FEATURES,
        "valid_start": VALID_START,
        "test_start": TEST_START,
        "train_nights": len(train),
        "test_nights": len(test),
        "baseline_valid_mae": round(baseline_valid, 3),
        "baseline_test_mae": round(baseline_test, 3),
        "models": {name: {k: round(v, 3) for k, v in r.items()} for name, r in results.items()},
        "test_mae_by_place": by_place.to_dict(orient="index"),
        "importance": ranking.round(4).to_dict(),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved {MODEL_PATH} and {METRICS_PATH}")
