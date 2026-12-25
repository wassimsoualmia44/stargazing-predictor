import json

import pandas as pd

from src.retrain import build_training_set, ratings_to_rows, should_keep
from src.train import FEATURES, TARGET


def fake_ratings():
    features = {name: 1.0 for name in FEATURES}
    features["fc_visibility_m"] = None          # a missing value, like real data
    return pd.DataFrame({"rating": [7, 3], "features_json": [json.dumps([features])] * 2})


def test_ratings_become_training_rows():
    rows = ratings_to_rows(fake_ratings())
    assert list(rows[TARGET]) == [7.0, 3.0]
    assert set(FEATURES) <= set(rows.columns)
    assert rows["fc_visibility_m"].isna().all()


def test_ratings_get_the_bigger_weight():
    train = pd.DataFrame({name: [0.0] * 5 for name in FEATURES + [TARGET]})
    combined, weights = build_training_set(train, ratings_to_rows(fake_ratings()), rating_weight=20)
    assert len(combined) == 7
    assert weights == [1.0] * 5 + [20.0] * 2


def test_only_keep_a_model_that_is_not_worse():
    assert should_keep(0.50, 0.53)
    assert should_keep(0.53, 0.53)
    assert not should_keep(0.56, 0.53)
