"""Forecasting evaluation metrics for daily revenue prediction (BRL and %)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def compute_mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean Absolute Error in target currency units (BRL)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root Mean Squared Error in target currency units (BRL)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_smape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Symmetric Mean Absolute Percentage Error (0-200%), safe against 0/0."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    num = np.abs(yt - yp)
    ratio = np.divide(num, denom, out=np.zeros_like(num, dtype=float), where=denom != 0.0)
    return float(100.0 * np.mean(ratio))


def compute_all_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute MAE, RMSE, and sMAPE consistently."""
    return {
        "MAE": compute_mae(y_true, y_pred),
        "RMSE": compute_rmse(y_true, y_pred),
        "sMAPE": compute_smape(y_true, y_pred),
    }
