from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler


def check_random_state(seed: Optional[int]):
    return np.random.default_rng(seed)


def as_2d_array(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {X.shape}.")
    return X


def one_hot(y, classes=None):
    y = np.asarray(y)
    if classes is None:
        classes = np.unique(y)
    mapping = {c: i for i, c in enumerate(classes)}
    Y = np.zeros((len(y), len(classes)), dtype=float)
    for i, label in enumerate(y):
        Y[i, mapping[label]] = 1.0
    return Y, np.asarray(classes)


def activation_fn(Z: np.ndarray, activation: str) -> np.ndarray:
    activation = activation.lower()
    if activation == "tanh":
        return np.tanh(Z)
    if activation == "relu":
        return np.maximum(Z, 0.0)
    if activation == "sigmoid":
        Z = np.clip(Z, -40, 40)
        return 1.0 / (1.0 + np.exp(-Z))
    if activation == "sine" or activation == "sin":
        return np.sin(Z)
    if activation == "linear":
        return Z
    if activation == "gelu":
        return 0.5 * Z * (1 + np.tanh(np.sqrt(2 / np.pi) * (Z + 0.044715 * Z**3)))
    raise ValueError(f"Unknown activation: {activation}")


def random_weights(n_in: int, n_out: int, rng, scale: float = 1.0):
    W = rng.normal(0.0, scale / np.sqrt(max(n_in, 1)), size=(n_in, n_out))
    b = rng.uniform(-scale, scale, size=(n_out,))
    return W, b


def ridge_solve(Phi: np.ndarray, Y: np.ndarray, alpha: float = 1e-3) -> np.ndarray:
    Phi = np.asarray(Phi, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    n_features = Phi.shape[1]
    A = Phi.T @ Phi + alpha * np.eye(n_features)
    B = Phi.T @ Y
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A) @ B


def add_bias(Phi: np.ndarray) -> np.ndarray:
    return np.hstack([Phi, np.ones((Phi.shape[0], 1), dtype=float)])


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)
    return softmax(scores, axis=1)


@dataclass
class FitSummary:
    n_samples: int
    n_features: int
    n_hidden: int
    alpha: float
