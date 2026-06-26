from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils.validation import check_is_fitted

from .utils import (
    activation_fn,
    add_bias,
    as_2d_array,
    check_random_state,
    normalize_scores,
    one_hot,
    random_weights,
    ridge_solve,
)


class _RidgeReadoutMixin:
    def _fit_readout(self, Phi, Y):
        self.coef_ = ridge_solve(add_bias(Phi), Y, alpha=self.alpha)
        return self

    def _readout(self, Phi):
        Y = add_bias(Phi) @ self.coef_
        if Y.shape[1] == 1:
            return Y.ravel()
        return Y


class RVFLRegressor(BaseEstimator, RegressorMixin, _RidgeReadoutMixin):
    """Random Vector Functional Link network for regression.

    The model concatenates the original input and randomized nonlinear hidden
    features, then learns the output layer with ridge regression.
    """

    def __init__(self, n_hidden=100, activation="tanh", alpha=1e-3, random_state=None, direct_link=True, scale=1.0):
        self.n_hidden = n_hidden
        self.activation = activation
        self.alpha = alpha
        self.random_state = random_state
        self.direct_link = direct_link
        self.scale = scale

    def fit(self, X, y):
        X = as_2d_array(X)
        y = np.asarray(y, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        rng = check_random_state(self.random_state)
        self.W_, self.b_ = random_weights(Xs.shape[1], self.n_hidden, rng, self.scale)
        H = activation_fn(Xs @ self.W_ + self.b_, self.activation)
        Phi = np.hstack([Xs, H]) if self.direct_link else H
        self._fit_readout(Phi, y)
        return self

    def predict(self, X):
        check_is_fitted(self, ["W_", "coef_"])
        X = as_2d_array(X)
        Xs = self.scaler_.transform(X)
        H = activation_fn(Xs @ self.W_ + self.b_, self.activation)
        Phi = np.hstack([Xs, H]) if self.direct_link else H
        return self._readout(Phi)


class RVFLClassifier(BaseEstimator, ClassifierMixin, _RidgeReadoutMixin):
    """Random Vector Functional Link network for classification."""

    def __init__(self, n_hidden=100, activation="tanh", alpha=1e-3, random_state=None, direct_link=True, scale=1.0):
        self.n_hidden = n_hidden
        self.activation = activation
        self.alpha = alpha
        self.random_state = random_state
        self.direct_link = direct_link
        self.scale = scale

    def fit(self, X, y):
        X = as_2d_array(X)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        Y, self.classes_ = one_hot(y)
        rng = check_random_state(self.random_state)
        self.W_, self.b_ = random_weights(Xs.shape[1], self.n_hidden, rng, self.scale)
        H = activation_fn(Xs @ self.W_ + self.b_, self.activation)
        Phi = np.hstack([Xs, H]) if self.direct_link else H
        self._fit_readout(Phi, Y)
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["W_", "coef_"])
        X = as_2d_array(X)
        Xs = self.scaler_.transform(X)
        H = activation_fn(Xs @ self.W_ + self.b_, self.activation)
        Phi = np.hstack([Xs, H]) if self.direct_link else H
        return add_bias(Phi) @ self.coef_

    def predict_proba(self, X):
        return normalize_scores(self.decision_function(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class ELMRegressor(RVFLRegressor):
    """Extreme Learning Machine regressor.

    This is the RVFL architecture without the direct input-output link.
    """

    def __init__(self, n_hidden=100, activation="tanh", alpha=1e-3, random_state=None, scale=1.0):
        super().__init__(n_hidden=n_hidden, activation=activation, alpha=alpha, random_state=random_state, direct_link=False, scale=scale)


class ELMClassifier(RVFLClassifier):
    """Extreme Learning Machine classifier."""

    def __init__(self, n_hidden=100, activation="tanh", alpha=1e-3, random_state=None, scale=1.0):
        super().__init__(n_hidden=n_hidden, activation=activation, alpha=alpha, random_state=random_state, direct_link=False, scale=scale)


class BLSRegressor(BaseEstimator, RegressorMixin, _RidgeReadoutMixin):
    """Broad Learning System regressor with random feature windows.

    The implementation creates several randomized feature windows, expands them
    through enhancement nodes, and learns a ridge readout.
    """

    def __init__(self, n_windows=4, n_features_per_window=25, n_enhancement=80, activation="tanh", alpha=1e-3, random_state=None, scale=1.0, direct_link=True):
        self.n_windows = n_windows
        self.n_features_per_window = n_features_per_window
        self.n_enhancement = n_enhancement
        self.activation = activation
        self.alpha = alpha
        self.random_state = random_state
        self.scale = scale
        self.direct_link = direct_link

    def _feature_map(self, Xs):
        Zs = []
        for W, b in zip(self.window_weights_, self.window_biases_):
            Zs.append(activation_fn(Xs @ W + b, self.activation))
        F = np.hstack(Zs)
        E = activation_fn(F @ self.W_enh_ + self.b_enh_, self.activation)
        return np.hstack([Xs, F, E]) if self.direct_link else np.hstack([F, E])

    def fit(self, X, y):
        X = as_2d_array(X)
        y = np.asarray(y, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        rng = check_random_state(self.random_state)
        self.window_weights_, self.window_biases_ = [], []
        for _ in range(self.n_windows):
            W, b = random_weights(Xs.shape[1], self.n_features_per_window, rng, self.scale)
            self.window_weights_.append(W)
            self.window_biases_.append(b)
        f_dim = self.n_windows * self.n_features_per_window
        self.W_enh_, self.b_enh_ = random_weights(f_dim, self.n_enhancement, rng, self.scale)
        Phi = self._feature_map(Xs)
        self._fit_readout(Phi, y)
        return self

    def predict(self, X):
        check_is_fitted(self, ["coef_", "window_weights_", "W_enh_"])
        X = as_2d_array(X)
        Xs = self.scaler_.transform(X)
        return self._readout(self._feature_map(Xs))


class BLSClassifier(BLSRegressor, ClassifierMixin):
    """Broad Learning System classifier."""

    def fit(self, X, y):
        X = as_2d_array(X)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        Y, self.classes_ = one_hot(y)
        rng = check_random_state(self.random_state)
        self.window_weights_, self.window_biases_ = [], []
        for _ in range(self.n_windows):
            W, b = random_weights(Xs.shape[1], self.n_features_per_window, rng, self.scale)
            self.window_weights_.append(W)
            self.window_biases_.append(b)
        f_dim = self.n_windows * self.n_features_per_window
        self.W_enh_, self.b_enh_ = random_weights(f_dim, self.n_enhancement, rng, self.scale)
        self._fit_readout(self._feature_map(Xs), Y)
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["coef_"])
        X = as_2d_array(X)
        Xs = self.scaler_.transform(X)
        return add_bias(self._feature_map(Xs)) @ self.coef_

    def predict_proba(self, X):
        return normalize_scores(self.decision_function(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class ESNRegressor(BaseEstimator, RegressorMixin, _RidgeReadoutMixin):
    """Echo State Network regressor with a fixed random reservoir.

    For 2D tabular input, feature columns are processed as a short sequence.
    For 3D input, use shape ``(n_samples, n_steps, n_features)``.
    """

    def __init__(self, n_reservoir=120, spectral_radius=0.9, input_scale=0.6, leak_rate=0.8, activation="tanh", alpha=1e-3, random_state=None, direct_link=True):
        self.n_reservoir = n_reservoir
        self.spectral_radius = spectral_radius
        self.input_scale = input_scale
        self.leak_rate = leak_rate
        self.activation = activation
        self.alpha = alpha
        self.random_state = random_state
        self.direct_link = direct_link

    def _prepare_sequence(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 2:
            return X[:, :, None]
        if X.ndim == 3:
            return X
        raise ValueError("ESN expects 2D or 3D input.")

    def _reservoir_states(self, Xseq):
        n, steps, n_in = Xseq.shape
        states = np.zeros((n, self.n_reservoir), dtype=float)
        for t in range(steps):
            u = Xseq[:, t, :] @ self.Win_
            pre = u + states @ self.Wres_
            new_state = activation_fn(pre, self.activation)
            states = (1.0 - self.leak_rate) * states + self.leak_rate * new_state
        return states

    def fit(self, X, y):
        Xseq = self._prepare_sequence(X)
        n, steps, n_in = Xseq.shape
        flat = Xseq.reshape(n, -1)
        self.scaler_ = StandardScaler().fit(flat)
        Xs = self.scaler_.transform(flat).reshape(n, steps, n_in)
        rng = check_random_state(self.random_state)
        self.Win_ = rng.normal(0, self.input_scale / np.sqrt(max(n_in, 1)), size=(n_in, self.n_reservoir))
        W = rng.normal(0, 1 / np.sqrt(self.n_reservoir), size=(self.n_reservoir, self.n_reservoir))
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        self.Wres_ = W * (self.spectral_radius / max(float(eig), 1e-8))
        H = self._reservoir_states(Xs)
        Phi = np.hstack([flat, H]) if self.direct_link else H
        self._fit_readout(Phi, np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        check_is_fitted(self, ["Win_", "Wres_", "coef_"])
        Xseq = self._prepare_sequence(X)
        n, steps, n_in = Xseq.shape
        flat = Xseq.reshape(n, -1)
        Xs = self.scaler_.transform(flat).reshape(n, steps, n_in)
        H = self._reservoir_states(Xs)
        Phi = np.hstack([flat, H]) if self.direct_link else H
        return self._readout(Phi)


class ESNClassifier(ESNRegressor, ClassifierMixin):
    """Echo State Network classifier."""

    def fit(self, X, y):
        Xseq = self._prepare_sequence(X)
        n, steps, n_in = Xseq.shape
        flat = Xseq.reshape(n, -1)
        self.scaler_ = StandardScaler().fit(flat)
        Xs = self.scaler_.transform(flat).reshape(n, steps, n_in)
        Y, self.classes_ = one_hot(y)
        rng = check_random_state(self.random_state)
        self.Win_ = rng.normal(0, self.input_scale / np.sqrt(max(n_in, 1)), size=(n_in, self.n_reservoir))
        W = rng.normal(0, 1 / np.sqrt(self.n_reservoir), size=(self.n_reservoir, self.n_reservoir))
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        self.Wres_ = W * (self.spectral_radius / max(float(eig), 1e-8))
        H = self._reservoir_states(Xs)
        Phi = np.hstack([flat, H]) if self.direct_link else H
        self._fit_readout(Phi, Y)
        return self

    def decision_function(self, X):
        Xseq = self._prepare_sequence(X)
        n, steps, n_in = Xseq.shape
        flat = Xseq.reshape(n, -1)
        Xs = self.scaler_.transform(flat).reshape(n, steps, n_in)
        H = self._reservoir_states(Xs)
        Phi = np.hstack([flat, H]) if self.direct_link else H
        return add_bias(Phi) @ self.coef_

    def predict_proba(self, X):
        return normalize_scores(self.decision_function(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class SCNRegressor(BaseEstimator, RegressorMixin, _RidgeReadoutMixin):
    """Stochastic Configuration Network-style regressor.

    This compact implementation incrementally selects random hidden nodes using
    residual correlation and then fits a regularized readout. It is designed for
    reproducible benchmarks, not as a full theoretical SCN implementation.
    """

    def __init__(self, n_nodes=80, candidate_pool=20, activation="tanh", alpha=1e-3, random_state=None, scale=1.0, direct_link=True):
        self.n_nodes = n_nodes
        self.candidate_pool = candidate_pool
        self.activation = activation
        self.alpha = alpha
        self.random_state = random_state
        self.scale = scale
        self.direct_link = direct_link

    def fit(self, X, y):
        X = as_2d_array(X)
        y_arr = np.asarray(y, dtype=float)
        Y = y_arr.reshape(-1, 1) if y_arr.ndim == 1 else y_arr
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        rng = check_random_state(self.random_state)

        residual = Y.copy()
        selected_W, selected_b, hidden_cols = [], [], []
        for _ in range(self.n_nodes):
            best_score = -np.inf
            best = None
            for _ in range(self.candidate_pool):
                W, b = random_weights(Xs.shape[1], 1, rng, self.scale)
                h = activation_fn(Xs @ W + b, self.activation)
                score = float(np.linalg.norm(h.T @ residual) / (np.linalg.norm(h) + 1e-12))
                if score > best_score:
                    best_score = score
                    best = (W, b, h)
            W, b, h = best
            selected_W.append(W.ravel())
            selected_b.append(float(b[0]))
            hidden_cols.append(h)
            H = np.hstack(hidden_cols)
            Phi = np.hstack([Xs, H]) if self.direct_link else H
            beta = ridge_solve(add_bias(Phi), Y, alpha=self.alpha)
            residual = Y - add_bias(Phi) @ beta
        self.W_ = np.vstack(selected_W).T
        self.b_ = np.asarray(selected_b)
        H = activation_fn(Xs @ self.W_ + self.b_, self.activation)
        Phi = np.hstack([Xs, H]) if self.direct_link else H
        self._fit_readout(Phi, Y)
        return self

    def predict(self, X):
        check_is_fitted(self, ["W_", "b_", "coef_"])
        X = as_2d_array(X)
        Xs = self.scaler_.transform(X)
        H = activation_fn(Xs @ self.W_ + self.b_, self.activation)
        Phi = np.hstack([Xs, H]) if self.direct_link else H
        return self._readout(Phi)


class SCNClassifier(SCNRegressor, ClassifierMixin):
    """Stochastic Configuration Network-style classifier."""

    def fit(self, X, y):
        Y, self.classes_ = one_hot(y)
        return super().fit(X, Y)

    def decision_function(self, X):
        pred = super().predict(X)
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        return pred

    def predict_proba(self, X):
        return normalize_scores(self.decision_function(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class RKSRegressor(BaseEstimator, RegressorMixin, _RidgeReadoutMixin):
    """Random kitchen sinks / random Fourier feature ridge regressor."""

    def __init__(self, n_components=160, gamma=0.5, alpha=1e-3, random_state=None, direct_link=True):
        self.n_components = n_components
        self.gamma = gamma
        self.alpha = alpha
        self.random_state = random_state
        self.direct_link = direct_link

    def _features(self, Xs):
        H = np.sqrt(2.0 / self.n_components) * np.cos(Xs @ self.W_ + self.b_)
        return np.hstack([Xs, H]) if self.direct_link else H

    def fit(self, X, y):
        X = as_2d_array(X)
        y = np.asarray(y, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        rng = check_random_state(self.random_state)
        self.W_ = rng.normal(0, np.sqrt(2 * self.gamma), size=(Xs.shape[1], self.n_components))
        self.b_ = rng.uniform(0, 2 * np.pi, size=self.n_components)
        self._fit_readout(self._features(Xs), y)
        return self

    def predict(self, X):
        check_is_fitted(self, ["W_", "coef_"])
        X = as_2d_array(X)
        Xs = self.scaler_.transform(X)
        return self._readout(self._features(Xs))


class RKSClassifier(RKSRegressor, ClassifierMixin):
    """Random kitchen sinks classifier with ridge readout."""

    def fit(self, X, y):
        X = as_2d_array(X)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        Y, self.classes_ = one_hot(y)
        rng = check_random_state(self.random_state)
        self.W_ = rng.normal(0, np.sqrt(2 * self.gamma), size=(Xs.shape[1], self.n_components))
        self.b_ = rng.uniform(0, 2 * np.pi, size=self.n_components)
        self._fit_readout(self._features(Xs), Y)
        return self

    def decision_function(self, X):
        X = as_2d_array(X)
        Xs = self.scaler_.transform(X)
        return add_bias(self._features(Xs)) @ self.coef_

    def predict_proba(self, X):
        return normalize_scores(self.decision_function(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
