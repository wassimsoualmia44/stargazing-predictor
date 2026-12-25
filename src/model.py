import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

# This class lives in its own file, not in train.py, on purpose. joblib saves a model by
# writing down where its class is defined. Running "py -m src.train" names that file
# "__main__", and the app couldn't find "__main__.FormulaPlusCorrection" when loading it.


class FormulaPlusCorrection(RegressorMixin, BaseEstimator):
    """Start from the formula's score on the forecast, then add a learned correction.

    The inner model doesn't predict the score itself. It learns how far off the formula
    usually is (true_score minus baseline_score) on nights like this one, and that
    correction is added on top. Weather services correct their raw forecasts the same way.
    X must be a pandas DataFrame with a baseline_score column.
    """

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y, sample_weight=None):
        correction = np.asarray(y, dtype=float) - X["baseline_score"].to_numpy()
        self.model_ = clone(self.model).fit(X, correction, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return np.clip(X["baseline_score"].to_numpy() + self.model_.predict(X), 0, 10)
