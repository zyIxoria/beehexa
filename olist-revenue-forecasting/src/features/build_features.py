"""Reusable, leakage-free time-series feature engineering for Olist daily revenue."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_LAGS: tuple[int, ...] = (1, 2, 3, 7, 14, 21, 28)
DEFAULT_WINDOWS: tuple[int, ...] = (7, 14, 28)


def add_lag_features(
    series: pd.Series,
    lags: Sequence[int] = DEFAULT_LAGS,
    prefix: str = "revenue_lag",
) -> pd.DataFrame:
    """Create strictly past lag features: lag_k(d) = series(d - k)."""
    if any(k <= 0 for k in lags):
        raise ValueError("All lag orders must be positive integers (>= 1).")
    cols = {f"{prefix}_{k}": series.shift(k) for k in lags}
    return pd.DataFrame(cols, index=series.index)


def add_rolling_features(
    series: pd.Series,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    prefix: str = "revenue_rolling",
) -> pd.DataFrame:
    """Create shifted rolling stats using only [d - w, ..., d - 1] for date d."""
    shifted = series.shift(1)
    cols: dict[str, pd.Series] = {}
    for w in windows:
        if w <= 1:
            raise ValueError("Rolling window size must be > 1.")
        roller = shifted.rolling(window=w, min_periods=w)
        cols[f"{prefix}_mean_{w}"] = roller.mean()
        cols[f"{prefix}_std_{w}"] = roller.std()
        cols[f"{prefix}_min_{w}"] = roller.min()
        cols[f"{prefix}_max_{w}"] = roller.max()
    return pd.DataFrame(cols, index=series.index)


def add_calendar_features(dates: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    """Create deterministic calendar and cyclical features known prior to date d."""
    dt = pd.DatetimeIndex(dates)
    dow = dt.day_of_week.astype(int)
    month = dt.month.astype(int)

    return pd.DataFrame(
        {
            "day_of_week": dow,
            "is_weekend": (dow >= 5).astype(int),
            "day_of_month": dt.day.astype(int),
            "month": month,
            "quarter": dt.quarter.astype(int),
            "day_of_year": dt.day_of_year.astype(int),
            "day_of_week_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "day_of_week_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "month_sin": np.sin(2.0 * np.pi * month / 12.0),
            "month_cos": np.cos(2.0 * np.pi * month / 12.0),
        },
        index=dt,
    )


def build_supervised_dataset(
    df: pd.DataFrame,
    input_date_col: str = "date",
    output_date_col: str = "order_purchase_timestamp",
    target_col: str = "daily_delivered_revenue",
    lags: Sequence[int] = DEFAULT_LAGS,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    drop_warmup: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build leakage-free supervised one-step-ahead forecasting dataset.

    Returns the sorted supervised DataFrame and a dictionary mapping each
    feature group name to its column list.
    """
    work = df[[input_date_col, target_col]].copy()
    work[input_date_col] = pd.to_datetime(work[input_date_col])
    work = work.sort_values(input_date_col).reset_index(drop=True)

    if work[input_date_col].duplicated().any():
        raise ValueError("Input dataframe contains duplicate dates.")

    # Verify daily continuity before computing positional shifts/rolling windows
    expected_dates = pd.date_range(work[input_date_col].min(), work[input_date_col].max(), freq="D")
    if len(work) != len(expected_dates) or not (work[input_date_col] == expected_dates).all():
        raise ValueError("Input series must be a continuous daily calendar without gaps.")

    work = work.set_index(input_date_col)
    target_series = work[target_col].astype(float)

    lag_df = add_lag_features(target_series, lags=lags)
    roll_df = add_rolling_features(target_series, windows=windows)
    cal_df = add_calendar_features(work.index)
    time_idx_series = pd.Series(np.arange(len(work), dtype=int), index=work.index, name="time_idx")

    feature_groups = {
        "lag_features": lag_df.columns.tolist(),
        "rolling_features": roll_df.columns.tolist(),
        "calendar_features": cal_df.columns.tolist(),
        "time_index": ["time_idx"],
    }

    combined = pd.concat([lag_df, roll_df, cal_df, time_idx_series, target_series], axis=1)
    if drop_warmup:
        combined = combined.dropna().copy()

    combined = combined.reset_index().rename(columns={input_date_col: output_date_col})
    combined[output_date_col] = combined[output_date_col].dt.strftime("%Y-%m-%d")

    return combined, feature_groups
