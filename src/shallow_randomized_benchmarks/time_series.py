from __future__ import annotations

import numpy as np


def make_lagged_matrix(series, look_back=12, horizon=1):
    series = np.asarray(series, dtype=float).ravel()
    series = series[np.isfinite(series)]
    if len(series) <= look_back + horizon:
        raise ValueError("Series is too short for the requested look_back and horizon.")
    X, y = [], []
    for i in range(look_back, len(series) - horizon + 1):
        X.append(series[i - look_back : i])
        y.append(series[i + horizon - 1])
    return np.asarray(X), np.asarray(y)


def recursive_forecast(model, history, steps=12, look_back=12):
    values = list(np.asarray(history, dtype=float).ravel())
    forecasts = []
    for _ in range(steps):
        x = np.asarray(values[-look_back:]).reshape(1, -1)
        yhat = float(np.asarray(model.predict(x)).ravel()[0])
        forecasts.append(yhat)
        values.append(yhat)
    return np.asarray(forecasts)


def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-12
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))
