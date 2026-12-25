import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from src.model import FormulaPlusCorrection
from src.train import FEATURES, TARGET, TEST_START, split_by_date


def test_split_keeps_the_future_for_testing():
    df = pd.DataFrame({"night_date": ["2026-05-30", "2026-05-31", "2026-06-01", "2026-06-02"]})
    train, test = split_by_date(df)
    assert train["night_date"].max() < TEST_START
    assert test["night_date"].min() >= TEST_START
    assert len(train) + len(test) == len(df)


def test_no_answers_hidden_in_the_inputs():
    assert TARGET not in FEATURES
    assert not any(column.endswith("_act") for column in FEATURES)


def fake_nights(n=50):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"baseline_score": rng.uniform(0, 9, n), "fc_humidity": rng.uniform(40, 100, n)})


def test_correction_is_learned_on_top_of_the_formula():
    X = fake_nights()
    y = X["baseline_score"] + 0.5            # the formula is always 0.5 too low
    model = FormulaPlusCorrection(LinearRegression()).fit(X, y)
    assert model.predict(X) == pytest.approx(y.clip(0, 10))


def test_corrected_score_stays_between_0_and_10():
    X = fake_nights()
    model = FormulaPlusCorrection(LinearRegression()).fit(X, X["baseline_score"] + 5)
    assert model.predict(X).max() <= 10


def test_model_can_be_copied_untrained():
    # retrain.py relies on clone(): same settings, no training
    copy = clone(FormulaPlusCorrection(LinearRegression()))
    assert isinstance(copy.model, LinearRegression)
    assert not hasattr(copy, "model_")
