"""Shallow randomized architectures and benchmark utilities."""

from .models import (
    RVFLRegressor,
    RVFLClassifier,
    ELMRegressor,
    ELMClassifier,
    BLSRegressor,
    BLSClassifier,
    ESNRegressor,
    ESNClassifier,
    SCNRegressor,
    SCNClassifier,
    RKSRegressor,
    RKSClassifier,
)
from .anomaly import RandomFeatureAnomalyDetector
from .uncertainty import ConformalRegressor, ConformalClassifier
from .time_series import make_lagged_matrix, recursive_forecast

__version__ = "0.1.0"

__all__ = [
    "RVFLRegressor",
    "RVFLClassifier",
    "ELMRegressor",
    "ELMClassifier",
    "BLSRegressor",
    "BLSClassifier",
    "ESNRegressor",
    "ESNClassifier",
    "SCNRegressor",
    "SCNClassifier",
    "RKSRegressor",
    "RKSClassifier",
    "RandomFeatureAnomalyDetector",
    "ConformalRegressor",
    "ConformalClassifier",
    "make_lagged_matrix",
    "recursive_forecast",
]
