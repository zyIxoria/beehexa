"""Model definitions, hyperparameter grids, and Expanding Window Validation."""

from __future__ import annotations

from itertools import product
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.evaluation.metrics import compute_all_metrics
from src.forecasting.recursive import (
    recursive_forecast_baseline,
    recursive_forecast_model,
)

DEFAULT_VALIDATION_FOLDS: list[dict[str, str]] = [
    {"fold": 1, "origin": "2018-04-03", "val_start": "2018-04-04", "val_end": "2018-04-17"},
    {"fold": 2, "origin": "2018-04-17", "val_start": "2018-04-18", "val_end": "2018-05-01"},
    {"fold": 3, "origin": "2018-05-01", "val_start": "2018-05-02", "val_end": "2018-05-15"},
    {"fold": 4, "origin": "2018-05-15", "val_start": "2018-05-16", "val_end": "2018-05-29"},
    {"fold": 5, "origin": "2018-05-29", "val_start": "2018-05-30", "val_end": "2018-06-12"},
]


def get_param_grid(model_family: str) -> list[dict[str, Any]]:
    """Return compact, reproducible hyperparameter grid for a model family."""
    if model_family == "Ridge Regression":
        return [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0)]

    if model_family == "Random Forest Regressor":
        return [
            {"n_estimators": n, "max_depth": d, "min_samples_leaf": m, "random_state": 42}
            for n, d, m in product((100, 200), (5, 10, None), (2, 4))
        ]

    if model_family == "XGBoost Regressor":
        return [
            {
                "n_estimators": n,
                "max_depth": d,
                "learning_rate": lr,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42,
            }
            for n, d, lr in product((100, 200), (2, 3, 5), (0.03, 0.05, 0.1))
        ]

    raise ValueError(f"No hyperparameter grid defined for {model_family}")


def build_estimator(model_family: str, params: dict[str, Any]) -> Any:
    """Instantiate an unfitted sklearn/xgboost estimator for the given family."""
    if model_family == "Ridge Regression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=params["alpha"])),
        ])

    if model_family == "Random Forest Regressor":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=params.get("random_state", 42),
            n_jobs=1,
        )

    if model_family == "XGBoost Regressor":
        return XGBRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            random_state=params.get("random_state", 42),
            objective="reg:squarederror",
            n_jobs=1,
            verbosity=0,
        )

    raise ValueError(f"Unknown model family: {model_family}")


def evaluate_config_across_folds(
    supervised_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    feature_columns: Sequence[str],
    date_col: str,
    target_col: str,
    analysis_start_date: str,
    folds: Sequence[dict[str, Any]],
    model_name: str,
    params: dict[str, Any] | None = None,
    horizon: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate a baseline or ML config across all expanding-window validation folds."""
    fold_records: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []

    for fold_info in folds:
        fold_id = int(fold_info["fold"])
        origin = fold_info["origin"]
        val_start = fold_info["val_start"]
        val_end = fold_info["val_end"]

        # History strictly up to and including forecast origin
        hist_slice = daily_df[daily_df["date"] <= origin].sort_values("date")
        val_slice = daily_df[(daily_df["date"] >= val_start) & (daily_df["date"] <= val_end)].sort_values("date")

        if len(val_slice) != horizon:
            raise ValueError(f"Fold {fold_id} expected {horizon} days, got {len(val_slice)}.")

        y_true = val_slice[target_col].to_numpy(dtype=float)
        val_dates = val_slice["date"].tolist()

        if model_name == "Naive Forecast":
            y_pred = recursive_forecast_baseline(hist_slice[target_col].to_numpy(dtype=float), horizon, "naive")
        elif model_name == "Seasonal Naive Forecast":
            y_pred = recursive_forecast_baseline(hist_slice[target_col].to_numpy(dtype=float), horizon, "seasonal_naive")
        else:
            if params is None:
                raise ValueError(f"params required for ML model {model_name}")
            train_slice = supervised_df[supervised_df[date_col] <= origin]
            X_train = train_slice[list(feature_columns)]
            y_train = train_slice[target_col].to_numpy(dtype=float)

            estimator = build_estimator(model_name, params)
            estimator.fit(X_train, y_train)

            y_pred = recursive_forecast_model(
                model=estimator,
                history_dates=hist_slice["date"].tolist(),
                history_values=hist_slice[target_col].to_numpy(dtype=float),
                forecast_dates=val_dates,
                analysis_start_date=analysis_start_date,
                feature_columns=feature_columns,
            )

        metrics = compute_all_metrics(y_true, y_pred)
        fold_records.append({
            "model_name": model_name,
            "fold": fold_id,
            "forecast_origin": origin,
            "val_start": val_start,
            "val_end": val_end,
            "train_rows": int((supervised_df[date_col] <= origin).sum()),
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "sMAPE": metrics["sMAPE"],
        })

        for step, (fdate, yt, yp) in enumerate(zip(val_dates, y_true, y_pred), start=1):
            pred_records.append({
                "forecast_origin": origin,
                "forecast_date": fdate,
                "horizon_step": step,
                "fold": fold_id,
                "model_name": model_name,
                "y_true": float(yt),
                "y_pred": float(yp),
                "absolute_error": float(abs(yt - yp)),
            })

    return pd.DataFrame(fold_records), pd.DataFrame(pred_records)
