from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .utils import activation_fn, as_2d_array, check_random_state, random_weights


class RandomFeatureAnomalyDetector(BaseEstimator, OutlierMixin):
    """Randomized-feature anomaly detector.

    The detector maps observations into a random nonlinear feature space and
    scores points by robust standardized distance from the training center.
    It is useful as a lightweight shallow-randomization anomaly baseline.
    """

    def __init__(self, n_hidden=160, activation="tanh", contamination=0.10, random_state=None, scale=1.0, include_input=True):
        self.n_hidden = n_hidden
        self.activation = activation
        self.contamination = contamination
        self.random_state = random_state
        self.scale = scale
        self.include_input = include_input

    def _map(self, Xs):
        H = activation_fn(Xs @ self.W_ + self.b_, self.activation)
        return np.hstack([Xs, H]) if self.include_input else H

    def fit(self, X, y=None):
        X = as_2d_array(X)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        rng = check_random_state(self.random_state)
        self.W_, self.b_ = random_weights(Xs.shape[1], self.n_hidden, rng, self.scale)
        Z = self._map(Xs)
        self.center_ = np.median(Z, axis=0)
        self.scale_ = np.median(np.abs(Z - self.center_), axis=0) + 1e-9
        Z_train = self._map(Xs)
        scores = np.mean(np.abs((Z_train - self.center_) / self.scale_), axis=1)
        self.threshold_ = np.quantile(scores, 1.0 - self.contamination)
        return self

    def score_samples(self, X):
        check_is_fitted(self, ["center_", "scale_", "threshold_"])
        X = as_2d_array(X)
        Xs = self.scaler_.transform(X)
        Z = self._map(Xs)
        return np.mean(np.abs((Z - self.center_) / self.scale_), axis=1)

    def decision_function(self, X):
        return self.score_samples(X) - self.threshold_

    def predict(self, X):
        return np.where(self.score_samples(X) > self.threshold_, -1, 1)
