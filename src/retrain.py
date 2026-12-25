import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone

from src.db import get_connection
from src.train import FEATURES, METRICS_PATH, MODEL_PATH, TARGET, load_data, model_mae, split_by_date

RATING_WEIGHT = 20          # one real rating counts as much as 20 formula-labelled nights
APP_RATINGS_CSV = Path("data/app_ratings.csv")   # downloaded from the live app's sidebar


def load_ratings(conn, csv_path=APP_RATINGS_CSV):
    """Ratings that saved their features: the ones on this computer plus any downloaded CSV."""
    ratings = pd.read_sql("SELECT * FROM user_ratings WHERE features_json IS NOT NULL", conn)
    if csv_path.exists():
        from_app = pd.read_csv(csv_path)
        from_app = from_app[from_app["features_json"].notna()]
        ratings = pd.concat([ratings, from_app], ignore_index=True)
    return ratings.drop_duplicates(subset=["location_id", "night_date", "rating", "created_at"])


def ratings_to_rows(ratings):
    """Turn each saved JSON feature list back into a normal row, with the rating as the label."""
    if ratings.empty:
        return pd.DataFrame(columns=FEATURES + [TARGET])
    rows = pd.DataFrame([json.loads(text)[0] for text in ratings["features_json"]])
    rows = rows.reindex(columns=FEATURES).astype(float)
    rows[TARGET] = ratings["rating"].to_numpy(dtype=float)
    return rows


def build_training_set(train, rating_rows, rating_weight=RATING_WEIGHT):
    """Stack the old training nights and the rated nights, and give each row a weight."""
    combined = pd.concat([train[FEATURES + [TARGET]], rating_rows[FEATURES + [TARGET]]],
                         ignore_index=True)
    weights = [1.0] * len(train) + [float(rating_weight)] * len(rating_rows)
    return combined, weights


def should_keep(new_mae, old_mae):
    """Only replace the live model if the new one is at least as good on the test nights."""
    return new_mae <= old_mae


if __name__ == "__main__":
    conn = get_connection()
    train, test = split_by_date(load_data(conn))
    rating_rows = ratings_to_rows(load_ratings(conn))
    print(f"Training nights: {len(train)}, rated nights: {len(rating_rows)}")
    if rating_rows.empty:
        print("No ratings with saved features yet. Nothing to retrain.")
        raise SystemExit

    old_model = joblib.load(MODEL_PATH)
    old_mae = model_mae(old_model, test)

    new_model = clone(old_model)   # same settings, but untrained
    X_y, weights = build_training_set(train, rating_rows)
    new_model.fit(X_y[FEATURES], X_y[TARGET], sample_weight=weights)
    new_mae = model_mae(new_model, test)
    print(f"Test MAE: old model {old_mae:.3f}, new model {new_mae:.3f}")

    if should_keep(new_mae, old_mae):
        joblib.dump(new_model, MODEL_PATH, compress=3)
        metrics = json.loads(METRICS_PATH.read_text())
        metrics["retrained_with_ratings"] = len(rating_rows)
        metrics["rating_weight"] = RATING_WEIGHT
        metrics["retrained_test_mae"] = round(new_mae, 3)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        print("Kept the new model. Commit models/ and push to update the app.")
    else:
        print("The new model is worse on the test nights, so the old one stays.")
