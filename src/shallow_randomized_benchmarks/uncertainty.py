from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted


class ConformalRegressor(BaseEstimator, RegressorMixin):
    """Split-conformal prediction interval wrapper for regressors."""

    def __init__(self, base_estimator, alpha=0.10, calibration_fraction=0.25, random_state=None):
        self.base_estimator = base_estimator
        self.alpha = alpha
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state

    def fit(self, X, y):
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X, y, test_size=self.calibration_fraction, random_state=self.random_state
        )
        self.estimator_ = clone(self.base_estimator)
        self.estimator_.fit(X_fit, y_fit)
        pred_cal = np.asarray(self.estimator_.predict(X_cal)).ravel()
        residual = np.abs(np.asarray(y_cal).ravel() - pred_cal)
        q = np.ceil((len(residual) + 1) * (1 - self.alpha)) / max(len(residual), 1)
        self.radius_ = float(np.quantile(residual, min(q, 1.0), method="higher"))
        return self

    def predict(self, X):
        check_is_fitted(self, ["estimator_", "radius_"])
        return self.estimator_.predict(X)

    def predict_interval(self, X):
        yhat = np.asarray(self.predict(X)).ravel()
        return yhat - self.radius_, yhat + self.radius_


class ConformalClassifier(BaseEstimator, ClassifierMixin):
    """Split-conformal prediction-set wrapper for classifiers."""

    def __init__(self, base_estimator, alpha=0.10, calibration_fraction=0.25, random_state=None):
        self.base_estimator = base_estimator
        self.alpha = alpha
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state

    def fit(self, X, y):
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X, y, test_size=self.calibration_fraction, random_state=self.random_state, stratify=y
        )
        self.estimator_ = clone(self.base_estimator)
        self.estimator_.fit(X_fit, y_fit)
        self.classes_ = self.estimator_.classes_
        proba = self.estimator_.predict_proba(X_cal)
        idx = np.array([np.where(self.classes_ == yy)[0][0] for yy in y_cal])
        scores = 1.0 - proba[np.arange(len(idx)), idx]
        q = np.ceil((len(scores) + 1) * (1 - self.alpha)) / max(len(scores), 1)
        self.threshold_ = float(np.quantile(scores, min(q, 1.0), method="higher"))
        return self

    def predict_proba(self, X):
        check_is_fitted(self, ["estimator_", "threshold_"])
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_set(self, X):
        proba = self.predict_proba(X)
        return proba >= (1.0 - self.threshold_)
