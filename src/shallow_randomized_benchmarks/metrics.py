from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score, roc_auc_score, average_precision_score


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-12))))


def regression_metrics(y_true, y_pred):
    return {"RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred), "MAPE": mape(y_true, y_pred)}


def classification_metrics(y_true, y_pred):
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "MacroF1": float(f1_score(y_true, y_pred, average="macro")),
    }


def anomaly_metrics(y_true, scores, labels):
    # y_true: 1 for anomaly, 0 for normal. labels: -1 anomaly, 1 normal.
    out = {}
    try:
        out["ROC_AUC"] = float(roc_auc_score(y_true, scores))
    except Exception:
        out["ROC_AUC"] = np.nan
    try:
        out["AveragePrecision"] = float(average_precision_score(y_true, scores))
    except Exception:
        out["AveragePrecision"] = np.nan
    out["F1"] = float(f1_score(y_true, labels == -1))
    return out
