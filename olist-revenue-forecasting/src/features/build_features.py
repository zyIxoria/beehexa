"""Reusable, leakage-free time-series feature engineering for daily e-commerce revenue."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

DEFAULT_LAGS: tuple[int, ...] = (1, 2, 3, 7, 14, 21, 28)
DEFAULT_DIRECT_LAGS: tuple[int, ...] = (1, 7, 14, 21, 28)
DEFAULT_WINDOWS: tuple[int, ...] = (7, 14, 28)


def add_lag_features(
    series: pd.Series,
    lags: Sequence[int] = DEFAULT_LAGS,
    prefix: str = "revenue_lag",
) -> pd.DataFrame:
    """Create strictly past lag features for one-step-ahead targets: lag_k(d) = series(d - k)."""
    if any(k <= 0 for k in lags):
        raise ValueError("All lag orders must be positive integers (>= 1).")
    cols = {f"{prefix}_{k}": series.shift(k) for k in lags}
    return pd.DataFrame(cols, index=series.index)


def add_rolling_features(
    series: pd.Series,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    prefix: str = "revenue_rolling",
) -> pd.DataFrame:
    """Create shifted rolling stats using only [d - w, ..., d - 1] for one-step target date d."""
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
    output_date_col: str = "order_date",
    target_col: str = "daily_delivered_revenue",
    lags: Sequence[int] = DEFAULT_LAGS,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    drop_warmup: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build leakage-free supervised one-step-ahead forecasting dataset."""
    work = df[[input_date_col, target_col]].copy()
    work[input_date_col] = pd.to_datetime(work[input_date_col])
    work = work.sort_values(input_date_col).reset_index(drop=True)

    if work[input_date_col].duplicated().any():
        raise ValueError("Input dataframe contains duplicate dates.")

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


# ---------------------------------------------------------------------------
# Direct Multi-Step (Multi-Output) Forecasting Pipeline (Task 05+)
# ---------------------------------------------------------------------------


def build_origin_calendar_features(dates: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    """Create calendar and cyclical features observable at forecast origin t."""
    dt = pd.DatetimeIndex(dates)
    dow = dt.day_of_week.astype(int)
    month = dt.month.astype(int)

    return pd.DataFrame(
        {
            "origin_day_of_week": dow,
            "origin_day_of_month": dt.day.astype(int),
            "origin_month": month,
            "origin_quarter": dt.quarter.astype(int),
            "origin_week_of_year": dt.isocalendar().week.to_numpy(dtype=int),
            "origin_is_weekend": (dow >= 5).astype(int),
            "origin_is_month_start": dt.is_month_start.astype(int),
            "origin_is_month_end": dt.is_month_end.astype(int),
            "origin_is_quarter_start": dt.is_quarter_start.astype(int),
            "origin_is_quarter_end": dt.is_quarter_end.astype(int),
            "origin_day_of_week_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "origin_day_of_week_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "origin_month_sin": np.sin(2.0 * np.pi * month / 12.0),
            "origin_month_cos": np.cos(2.0 * np.pi * month / 12.0),
        },
        index=dt,
    )


def build_future_horizon_calendar_features(
    dates: pd.Series | pd.DatetimeIndex,
    horizon: int = 14,
) -> pd.DataFrame:
    """Create deterministic calendar summary features over [t + 1, ..., t + horizon]."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    dt = pd.DatetimeIndex(dates)
    offsets = [pd.Timedelta(days=h) for h in range(1, horizon + 1)]

    has_month_start = np.zeros(len(dt), dtype=int)
    has_month_end = np.zeros(len(dt), dtype=int)
    has_quarter_start = np.zeros(len(dt), dtype=int)
    has_quarter_end = np.zeros(len(dt), dtype=int)

    for delta in offsets:
        f_dt = dt + delta
        has_month_start |= f_dt.is_month_start.astype(int)
        has_month_end |= f_dt.is_month_end.astype(int)
        has_quarter_start |= f_dt.is_quarter_start.astype(int)
        has_quarter_end |= f_dt.is_quarter_end.astype(int)

    h_end_dt = dt + pd.Timedelta(days=horizon)
    h_end_month = h_end_dt.month.to_numpy(dtype=int)

    return pd.DataFrame(
        {
            "future_horizon_crosses_month": (h_end_month != dt.month.to_numpy(dtype=int)).astype(int),
            "future_horizon_has_month_start": has_month_start,
            "future_horizon_has_month_end": has_month_end,
            "future_horizon_has_quarter_start": has_quarter_start,
            "future_horizon_has_quarter_end": has_quarter_end,
            "future_h_end_month_sin": np.sin(2.0 * np.pi * h_end_month / 12.0),
            "future_h_end_month_cos": np.cos(2.0 * np.pi * h_end_month / 12.0),
        },
        index=dt,
    )


def build_direct_lag_features(
    series: pd.Series,
    lags: Sequence[int] = DEFAULT_DIRECT_LAGS,
    prefix: str = "revenue_lag",
) -> pd.DataFrame:
    """Create origin-aligned lags so revenue_lag_k(t) = series(t - k + 1).

    At forecast origin t:
      - revenue_lag_1(t) = series(t)     (1 day before t+1)
      - revenue_lag_7(t) = series(t - 6) (7 days before t+1, same weekday)
    """
    if any(k <= 0 for k in lags):
        raise ValueError("All lag orders must be >= 1.")
    cols = {f"{prefix}_{k}": series.shift(k - 1) for k in lags}
    return pd.DataFrame(cols, index=series.index)


def build_direct_rolling_features(
    series: pd.Series,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    prefix: str = "revenue_roll",
) -> pd.DataFrame:
    """Create rolling stats over [t - w + 1, ..., t], strictly ending at origin t."""
    cols: dict[str, pd.Series] = {}
    for w in windows:
        if w <= 1:
            raise ValueError("Rolling window size must be > 1.")
        roller = series.rolling(window=w, min_periods=w)
        mean_s = roller.mean()
        std_s = roller.std()
        cols[f"{prefix}_mean_{w}"] = mean_s
        cols[f"{prefix}_std_{w}"] = std_s
        cols[f"{prefix}_min_{w}"] = roller.min()
        cols[f"{prefix}_max_{w}"] = roller.max()
        if w in (7, 28):
            cv_vals = np.where(mean_s > 0.0, std_s / mean_s, np.nan)
            cols[f"{prefix}_cv_{w}"] = pd.Series(cv_vals, index=series.index)
    return pd.DataFrame(cols, index=series.index)


def build_trend_momentum_features(
    series: pd.Series,
    roll_df: pd.DataFrame,
    analysis_start_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Create leakage-free trend and momentum features computed strictly up to origin t."""
    idx_dt = pd.DatetimeIndex(series.index)
    start_dt = pd.Timestamp(analysis_start_date).normalize() if analysis_start_date else idx_dt.min().normalize()
    time_idx = pd.Series((idx_dt - start_dt).days, index=series.index, name="time_idx", dtype=int)

    prev_1 = series.shift(1)
    prev_7 = series.shift(7)
    pct_1d = pd.Series(np.where(prev_1 > 0.0, (series - prev_1) / prev_1, np.nan), index=series.index)
    pct_7d = pd.Series(np.where(prev_7 > 0.0, (series - prev_7) / prev_7, np.nan), index=series.index)

    mean_7 = roll_df["revenue_roll_mean_7"]
    mean_14 = roll_df["revenue_roll_mean_14"]
    mean_28 = roll_df["revenue_roll_mean_28"]

    ma_diff_7_28 = mean_7 - mean_28
    ma_ratio_7_28 = pd.Series(np.where(mean_28 > 0.0, mean_7 / mean_28, np.nan), index=series.index)
    momentum_7d = mean_7 - mean_7.shift(7)
    momentum_14d = mean_14 - mean_14.shift(14)

    return pd.DataFrame(
        {
            "time_idx": time_idx,
            "rev_pct_change_1d": pct_1d,
            "rev_pct_change_7d": pct_7d,
            "ma_diff_7_28": ma_diff_7_28,
            "ma_ratio_7_28": ma_ratio_7_28,
            "momentum_7d": momentum_7d,
            "momentum_14d": momentum_14d,
        },
        index=series.index,
    )


def build_multioutput_targets(
    series: pd.Series,
    horizon: int = 14,
    prefix: str = "target_horizon",
) -> pd.DataFrame:
    """Construct target_horizon_01..target_horizon_{horizon} = series(t + h)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    cols = {f"{prefix}_{h:02d}": series.shift(-h) for h in range(1, horizon + 1)}
    return pd.DataFrame(cols, index=series.index)


def get_purged_train_mask(
    forecast_origins: Sequence[str] | pd.Series,
    eval_origin: str | pd.Timestamp,
    horizon: int = 14,
) -> np.ndarray:
    """Return boolean mask of training origins whose full horizon ends on/before eval_origin.

    Enforces origin + horizon days <= eval_origin (equivalently origin <= eval_origin - horizon),
    guaranteeing zero target-window overlap past eval_origin.
    """
    origins_dt = pd.to_datetime(pd.Series(forecast_origins)).dt.normalize()
    cutoff_dt = pd.Timestamp(eval_origin).normalize() - pd.Timedelta(days=horizon)
    return (origins_dt <= cutoff_dt).to_numpy(dtype=bool)


def build_direct_supervised_dataset(
    df: pd.DataFrame,
    input_date_col: str = "date",
    target_col: str = "daily_delivered_revenue",
    horizon: int = 14,
    lags: Sequence[int] = DEFAULT_DIRECT_LAGS,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    analysis_start_date: str | pd.Timestamp | None = None,
    drop_incomplete: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Direct Multi-Output supervised dataset indexed by forecast_origin t."""
    work = df[[input_date_col, target_col]].copy()
    work[input_date_col] = pd.to_datetime(work[input_date_col]).dt.normalize()
    work = work.sort_values(input_date_col).reset_index(drop=True)

    if work[input_date_col].duplicated().any():
        raise ValueError("Input dataframe contains duplicate dates.")

    expected_dates = pd.date_range(work[input_date_col].min(), work[input_date_col].max(), freq="D")
    if len(work) != len(expected_dates) or not (work[input_date_col] == expected_dates).all():
        raise ValueError("Input series must be a continuous daily calendar without gaps.")

    work = work.set_index(input_date_col)
    series = work[target_col].astype(float)

    origin_cal_df = build_origin_calendar_features(work.index)
    future_cal_df = build_future_horizon_calendar_features(work.index, horizon=horizon)
    lag_df = build_direct_lag_features(series, lags=lags)
    roll_df = build_direct_rolling_features(series, windows=windows)
    trend_df = build_trend_momentum_features(series, roll_df, analysis_start_date=analysis_start_date)
    target_df = build_multioutput_targets(series, horizon=horizon)

    feature_groups = {
        "origin_calendar_features": origin_cal_df.columns.tolist(),
        "future_calendar_features": future_cal_df.columns.tolist(),
        "lag_features": lag_df.columns.tolist(),
        "rolling_features": roll_df.columns.tolist(),
        "trend_momentum_features": trend_df.columns.tolist(),
    }
    feature_columns = (
        feature_groups["origin_calendar_features"]
        + feature_groups["future_calendar_features"]
        + feature_groups["lag_features"]
        + feature_groups["rolling_features"]
        + feature_groups["trend_momentum_features"]
    )
    target_columns = target_df.columns.tolist()

    combined = pd.concat([origin_cal_df, future_cal_df, lag_df, roll_df, trend_df, target_df], axis=1)
    if drop_incomplete:
        combined = combined.dropna().copy()

    for tcol in target_columns:
        if drop_incomplete:
            combined[tcol] = combined[tcol].astype(np.int64)

    combined = combined.reset_index().rename(columns={input_date_col: "forecast_origin"})
    combined["forecast_origin"] = combined["forecast_origin"].dt.strftime("%Y-%m-%d")

    metadata: dict[str, Any] = {
        "strategy": "direct_multi_output",
        "horizon": int(horizon),
        "n_samples": int(len(combined)),
        "n_features": int(len(feature_columns)),
        "n_targets": int(len(target_columns)),
        "first_origin": str(combined["forecast_origin"].iloc[0]) if len(combined) else None,
        "last_origin": str(combined["forecast_origin"].iloc[-1]) if len(combined) else None,
        "feature_columns": feature_columns,
        "target_columns": target_columns,
        "feature_groups": feature_groups,
        "horizon_offsets_days": {tcol: h for h, tcol in enumerate(target_columns, start=1)},
    }
    return combined, metadata
