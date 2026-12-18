"""Recursive 14-day forecasting utilities with strict leakage prevention."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.features.build_features import DEFAULT_LAGS, DEFAULT_WINDOWS


def build_single_step_features(
    history_values: Sequence[float] | np.ndarray,
    forecast_date: str | pd.Timestamp,
    analysis_start_date: str | pd.Timestamp,
    feature_columns: Sequence[str],
    lags: Sequence[int] = DEFAULT_LAGS,
    windows: Sequence[int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """Construct a single-row feature DataFrame for forecast_date using strictly prior history.

    Parameters
    ----------
    history_values:
        Ordered daily revenue values ending at (forecast_date - 1 day).
        Must contain at least max(max(lags), max(windows)) = 28 values.
    forecast_date:
        Target calendar date to predict.
    analysis_start_date:
        Start date of the main series (e.g. 2023-01-01) where time_idx == 0.
    feature_columns:
        Exact ordered list of feature column names expected by the model.
    """
    min_hist = max(max(lags), max(windows))
    hist = np.asarray(history_values, dtype=float)
    if hist.ndim != 1 or len(hist) < min_hist:
        raise ValueError(f"Need at least {min_hist} historical daily values, got {len(hist)}.")

    fdate = pd.Timestamp(forecast_date).normalize()
    start_dt = pd.Timestamp(analysis_start_date).normalize()

    row: dict[str, float | int] = {}

    # Strictly prior lags: hist[-1] corresponds to (forecast_date - 1 day)
    for k in lags:
        row[f"revenue_lag_{k}"] = float(hist[-k])

    # Strictly prior rolling stats over [d - w, ..., d - 1]
    for w in windows:
        win_vals = hist[-w:]
        row[f"revenue_rolling_mean_{w}"] = float(np.mean(win_vals))
        row[f"revenue_rolling_std_{w}"] = float(np.std(win_vals, ddof=1))
        row[f"revenue_rolling_min_{w}"] = float(np.min(win_vals))
        row[f"revenue_rolling_max_{w}"] = float(np.max(win_vals))

    # Deterministic calendar features for forecast_date
    dow = int(fdate.day_of_week)
    month = int(fdate.month)
    row["day_of_week"] = dow
    row["is_weekend"] = int(dow >= 5)
    row["day_of_month"] = int(fdate.day)
    row["month"] = month
    row["quarter"] = int(fdate.quarter)
    row["day_of_year"] = int(fdate.day_of_year)
    row["day_of_week_sin"] = float(np.sin(2.0 * np.pi * dow / 7.0))
    row["day_of_week_cos"] = float(np.cos(2.0 * np.pi * dow / 7.0))
    row["month_sin"] = float(np.sin(2.0 * np.pi * month / 12.0))
    row["month_cos"] = float(np.cos(2.0 * np.pi * month / 12.0))

    # Deterministic time index from analysis_start_date
    row["time_idx"] = int((fdate - start_dt).days)

    missing = [col for col in feature_columns if col not in row]
    if missing:
        raise KeyError(f"Missing expected feature columns: {missing}")

    return pd.DataFrame([{col: row[col] for col in feature_columns}])


def recursive_forecast_baseline(
    history_values: Sequence[float] | np.ndarray,
    horizon: int,
    strategy: str,
) -> np.ndarray:
    """Generate multi-step baseline forecasts recursively from prior history only."""
    hist = list(np.asarray(history_values, dtype=float))
    if strategy == "naive":
        if len(hist) < 1:
            raise ValueError("Naive forecast requires at least 1 historical value.")
        preds = []
        for _ in range(horizon):
            y_hat = float(hist[-1])
            preds.append(y_hat)
            hist.append(y_hat)
        return np.asarray(preds, dtype=float)

    if strategy == "seasonal_naive":
        if len(hist) < 7:
            raise ValueError("Seasonal Naive forecast requires at least 7 historical values.")
        preds = []
        for _ in range(horizon):
            y_hat = float(hist[-7])
            preds.append(y_hat)
            hist.append(y_hat)
        return np.asarray(preds, dtype=float)

    raise ValueError(f"Unknown baseline strategy: {strategy}")


def recursive_forecast_model(
    model: Any,
    history_dates: Sequence[str | pd.Timestamp],
    history_values: Sequence[float] | np.ndarray,
    forecast_dates: Sequence[str | pd.Timestamp],
    analysis_start_date: str | pd.Timestamp,
    feature_columns: Sequence[str],
) -> np.ndarray:
    """Generate multi-step forecasts recursively using a trained one-step ML model.

    Crucially, history_dates/history_values must end at the forecast origin
    (the day immediately preceding forecast_dates[0]). Actual future targets are
    never passed into this function.
    """
    h_dates = [pd.Timestamp(d).normalize() for d in history_dates]
    h_vals = list(np.asarray(history_values, dtype=float))
    f_dates = [pd.Timestamp(d).normalize() for d in forecast_dates]

    if len(h_dates) != len(h_vals):
        raise ValueError("history_dates and history_values must have identical length.")
    if len(f_dates) == 0:
        raise ValueError("forecast_dates must be non-empty.")

    # Verify strict contiguous chronological alignment between origin and forecast_dates[0]
    expected_first = h_dates[-1] + pd.Timedelta(days=1)
    if f_dates[0] != expected_first:
        raise ValueError(
            f"Forecast must start immediately after origin ({expected_first.date()}), got {f_dates[0].date()}."
        )

    preds: list[float] = []
    for step_idx, fdate in enumerate(f_dates):
        if step_idx > 0 and fdate != f_dates[step_idx - 1] + pd.Timedelta(days=1):
            raise ValueError("forecast_dates must be consecutive daily dates.")

        X_step = build_single_step_features(
            history_values=h_vals,
            forecast_date=fdate,
            analysis_start_date=analysis_start_date,
            feature_columns=feature_columns,
        )
        y_hat = float(model.predict(X_step)[0])
        preds.append(y_hat)
        h_vals.append(y_hat)

    return np.asarray(preds, dtype=float)
