import numpy as np
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split

from shallow_randomized_benchmarks import (
    RVFLRegressor,
    ELMRegressor,
    BLSRegressor,
    ESNRegressor,
    SCNRegressor,
    RKSRegressor,
    RVFLClassifier,
    BLSClassifier,
    RandomFeatureAnomalyDetector,
    ConformalRegressor,
)


def test_regressors_fit_predict_shapes():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0, test_size=0.2)
    models = [
        RVFLRegressor(n_hidden=12, random_state=0),
        ELMRegressor(n_hidden=12, random_state=0),
        BLSRegressor(n_windows=2, n_features_per_window=6, n_enhancement=10, random_state=0),
        ESNRegressor(n_reservoir=12, random_state=0),
        SCNRegressor(n_nodes=8, candidate_pool=4, random_state=0),
        RKSRegressor(n_components=16, random_state=0),
    ]
    for model in models:
        model.fit(X_train, y_train)
        pred = model.predict(X_test[:7])
        assert np.asarray(pred).shape[0] == 7
        assert np.isfinite(pred).all()


def test_classifiers_fit_predict():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0, stratify=y)
    for model in [RVFLClassifier(n_hidden=12, random_state=0), BLSClassifier(n_windows=2, n_features_per_window=5, n_enhancement=8, random_state=0)]:
        model.fit(X_train, y_train)
        pred = model.predict(X_test[:10])
        proba = model.predict_proba(X_test[:10])
        assert pred.shape[0] == 10
        assert proba.shape[0] == 10
        assert np.allclose(proba.sum(axis=1), 1.0)


def test_anomaly_detector():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    det = RandomFeatureAnomalyDetector(n_hidden=20, random_state=0, contamination=0.1)
    det.fit(X)
    scores = det.score_samples(X[:5])
    labels = det.predict(X[:5])
    assert scores.shape == (5,)
    assert set(labels).issubset({-1, 1})


def test_conformal_regressor_interval():
    X, y = load_diabetes(return_X_y=True)
    model = ConformalRegressor(RVFLRegressor(n_hidden=16, random_state=0), alpha=0.1, random_state=0)
    model.fit(X, y)
    lo, hi = model.predict_interval(X[:5])
    assert lo.shape == hi.shape == (5,)
    assert np.all(hi >= lo)
