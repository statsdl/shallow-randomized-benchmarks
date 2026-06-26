from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_linnerud, load_wine


@dataclass
class DatasetBundle:
    name: str
    X: np.ndarray
    y: np.ndarray
    task: str
    description: str = ""


def _finite_xy(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y.astype(float))
    return X[mask], y[mask]


def _limit(X, y, max_samples=1200, seed=0):
    if len(y) <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=max_samples, replace=False)
    return X[idx], y[idx]


def classification_datasets(max_samples: int = 1200):
    """Five real classification datasets or real-data derived classification tasks."""
    out = []

    iris = load_iris()
    out.append(DatasetBundle("iris", iris.data, iris.target, "classification", "UCI Iris species classification."))

    wine = load_wine()
    out.append(DatasetBundle("wine", wine.data, wine.target, "classification", "Wine cultivar classification."))

    bc = load_breast_cancer()
    out.append(DatasetBundle("breast_cancer", bc.data, bc.target, "classification", "Breast cancer diagnostic classification."))

    digits = load_digits()
    X, y = _limit(digits.data, digits.target, max_samples=max_samples)
    out.append(DatasetBundle("digits", X, y, "classification", "Handwritten digit classification."))

    diabetes = load_diabetes()
    y = np.digitize(diabetes.target, np.quantile(diabetes.target, [0.33, 0.66]))
    out.append(DatasetBundle("diabetes_risk_tertile", diabetes.data, y, "classification", "Diabetes progression converted to low/medium/high risk tertiles."))

    return out


def regression_datasets(max_samples: int = 1200):
    """Five real regression datasets or real-data derived regression tasks."""
    out = []

    diabetes = load_diabetes()
    out.append(DatasetBundle("diabetes", diabetes.data, diabetes.target, "regression", "Diabetes progression regression."))

    linnerud = load_linnerud()
    target_names = ["weight", "waist", "pulse"]
    for i, name in enumerate(target_names):
        out.append(DatasetBundle(f"linnerud_{name}", linnerud.data, linnerud.target[:, i], "regression", f"Linnerud physiological regression target: {name}."))

    wine = load_wine()
    # Predict alcohol content from the remaining chemical measurements.
    alcohol = wine.data[:, 0]
    X = wine.data[:, 1:]
    out.append(DatasetBundle("wine_alcohol", X, alcohol, "regression", "Wine alcohol-content regression from chemical features."))

    return out


def anomaly_datasets(max_samples: int = 1200):
    """Five real anomaly-detection datasets created by selecting one real class as anomaly."""
    out = []

    iris = load_iris()
    out.append(DatasetBundle("iris_setosa_anomaly", iris.data, (iris.target == 0).astype(int), "anomaly", "Setosa observations treated as anomalies."))

    wine = load_wine()
    out.append(DatasetBundle("wine_class2_anomaly", wine.data, (wine.target == 2).astype(int), "anomaly", "Wine class 2 treated as anomaly."))

    bc = load_breast_cancer()
    # malignant is class 0 in sklearn; anomalies are malignant cases.
    out.append(DatasetBundle("breast_cancer_malignant_anomaly", bc.data, (bc.target == 0).astype(int), "anomaly", "Malignant observations treated as anomalies."))

    digits = load_digits()
    X, y = _limit(digits.data, digits.target, max_samples=max_samples)
    out.append(DatasetBundle("digits_zero_anomaly", X, (y == 0).astype(int), "anomaly", "Digit zero treated as anomaly."))

    diabetes = load_diabetes()
    out.append(DatasetBundle("diabetes_high_progression_anomaly", diabetes.data, (diabetes.target > np.quantile(diabetes.target, 0.90)).astype(int), "anomaly", "Top decile diabetes progression treated as anomaly."))

    return out


def time_series_datasets():
    """Five real time-series datasets from statsmodels."""
    import statsmodels.api as sm

    out = []

    sunspots = sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(dtype=float)
    out.append(DatasetBundle("sunspots", np.arange(len(sunspots)).reshape(-1, 1), sunspots, "time_series", "Annual sunspot activity."))

    nile = sm.datasets.nile.load_pandas().data["volume"].to_numpy(dtype=float)
    out.append(DatasetBundle("nile", np.arange(len(nile)).reshape(-1, 1), nile, "time_series", "Annual Nile river flow volume."))

    co2 = sm.datasets.co2.load_pandas().data["co2"].interpolate().dropna().to_numpy(dtype=float)
    # Downsample by month-like stride for speed while preserving structure.
    co2 = co2[::4]
    out.append(DatasetBundle("co2", np.arange(len(co2)).reshape(-1, 1), co2, "time_series", "Atmospheric CO2 measurements."))

    macro = sm.datasets.macrodata.load_pandas().data["realgdp"].to_numpy(dtype=float)
    out.append(DatasetBundle("macro_realgdp", np.arange(len(macro)).reshape(-1, 1), macro, "time_series", "US real GDP quarterly series."))

    elnino = sm.datasets.elnino.load_pandas().data.drop(columns=["YEAR"]).to_numpy(dtype=float).ravel()
    out.append(DatasetBundle("elnino_temperature", np.arange(len(elnino)).reshape(-1, 1), elnino, "time_series", "Monthly El Niño sea-surface temperature series."))

    return out


def uncertainty_datasets(max_samples: int = 1200):
    """Five real datasets for split-conformal regression uncertainty benchmarking."""
    return regression_datasets(max_samples=max_samples)


def all_dataset_groups(max_samples: int = 1200):
    return {
        "classification": classification_datasets(max_samples=max_samples),
        "regression": regression_datasets(max_samples=max_samples),
        "anomaly": anomaly_datasets(max_samples=max_samples),
        "time_series": time_series_datasets(),
        "uncertainty": uncertainty_datasets(max_samples=max_samples),
    }
