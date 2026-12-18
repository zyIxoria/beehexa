"""Forecasting evaluation metrics for daily revenue prediction (currency units and %)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def compute_mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean Absolute Error in target currency units."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root Mean Squared Error in target currency units."""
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


def compute_mape(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[float, int]:
    """Mean Absolute Percentage Error (%), transparently excluding zero actuals.

    Returns
    -------
    (mape_pct, n_excluded)
        `mape_pct` is `float('nan')` if all actual values are zero; otherwise
        average `100 * |y_true - y_pred| / |y_true|` over non-zero actuals.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    nonzero_mask = yt != 0.0
    n_excluded = int(np.sum(~nonzero_mask))
    if not np.any(nonzero_mask):
        return float("nan"), n_excluded
    ape = np.abs(yt[nonzero_mask] - yp[nonzero_mask]) / np.abs(yt[nonzero_mask])
    return float(100.0 * np.mean(ape)), n_excluded


def compute_all_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute MAE, RMSE, and sMAPE consistently."""
    return {
        "MAE": compute_mae(y_true, y_pred),
        "RMSE": compute_rmse(y_true, y_pred),
        "sMAPE": compute_smape(y_true, y_pred),
    }


def compute_forecast_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float | int]:
    """Compute MAE, RMSE, MAPE (with zero-denominator tracking), and sMAPE."""
    mape_val, n_excluded = compute_mape(y_true, y_pred)
    return {
        "MAE": compute_mae(y_true, y_pred),
        "RMSE": compute_rmse(y_true, y_pred),
        "MAPE": mape_val,
        "sMAPE": compute_smape(y_true, y_pred),
        "mape_excluded_count": n_excluded,
    }
