import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src.db import get_connection
from src.model import FormulaPlusCorrection
from src.train import FEATURES, TARGET, load_data, split_by_date

# HistGradientBoostingRegressor's own defaults, to compare the search against
DEFAULTS = {"model__learning_rate": 0.1, "model__max_leaf_nodes": 31, "model__min_samples_leaf": 20}

if __name__ == "__main__":
    train, _ = split_by_date(load_data(get_connection()))   # the test nights are never used here
    search = GridSearchCV(
        FormulaPlusCorrection(HistGradientBoostingRegressor(random_state=42)),
        param_grid={
            "model__learning_rate": [0.05, 0.1],
            "model__max_leaf_nodes": [15, 31],
            "model__min_samples_leaf": [20, 50],
        },
        # 4 checks, each one trains on older nights and tests on the next slice of time
        cv=TimeSeriesSplit(n_splits=4),
        scoring="neg_mean_absolute_error",
    )
    search.fit(train[FEATURES], train[TARGET])

    results = pd.DataFrame(search.cv_results_["params"])
    results["mae"] = -search.cv_results_["mean_test_score"]
    print(results.sort_values("mae").round(4).to_string(index=False))

    default_mae = results.loc[(results[list(DEFAULTS)] == pd.Series(DEFAULTS)).all(axis=1), "mae"].iloc[0]
    print(f"\nBest settings: {search.best_params_}, MAE {-search.best_score_:.4f}")
    print(f"Default settings: MAE {default_mae:.4f}")
    print(f"Tuning makes the error {default_mae + search.best_score_:.4f} smaller.")
    print("If that's tiny, keep the defaults in train.py: simpler, and just as good.")
