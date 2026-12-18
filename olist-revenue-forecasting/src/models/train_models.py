"""Model definitions, controlled hyperparameter grids, and Direct Multi-Output evaluation."""

from __future__ import annotations

import time
from itertools import product
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.evaluation.metrics import compute_all_metrics, compute_forecast_metrics
from src.features.build_features import get_purged_train_mask
from src.forecasting.recursive import (
    recursive_forecast_baseline,
    recursive_forecast_model,
)


def build_expanding_folds(
    first_origin: str | pd.Timestamp,
    n_folds: int = 5,
    horizon: int = 14,
) -> list[dict[str, Any]]:
    """Build consecutive non-overlapping expanding-window validation/test folds."""
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    base_origin = pd.Timestamp(first_origin).normalize()
    folds: list[dict[str, Any]] = []
    for idx in range(n_folds):
        origin_dt = base_origin + pd.Timedelta(days=idx * horizon)
        val_start_dt = origin_dt + pd.Timedelta(days=1)
        val_end_dt = origin_dt + pd.Timedelta(days=horizon)
        folds.append(
            {
                "fold": idx + 1,
                "origin": origin_dt.strftime("%Y-%m-%d"),
                "val_start": val_start_dt.strftime("%Y-%m-%d"),
                "val_end": val_end_dt.strftime("%Y-%m-%d"),
            }
        )
    return folds


def get_param_grid(model_family: str) -> list[dict[str, Any]]:
    """Return compact, reproducible hyperparameter grid for Direct Multi-Output models."""
    if model_family == "Ridge Regression":
        return [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0)]

    if model_family == "Random Forest Regressor":
        return [
            {
                "n_estimators": n,
                "max_depth": d,
                "min_samples_split": mss,
                "min_samples_leaf": msl,
                "max_features": mf,
                "random_state": 42,
            }
            for n, d, mss, msl, mf in product(
                (200,),
                (6, 12, None),
                (2, 6),
                (2, 4),
                ("sqrt", 0.5),
            )
        ]

    if model_family == "XGBoost Regressor":
        return [
            {
                "n_estimators": n,
                "max_depth": d,
                "learning_rate": lr,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": rl,
                "random_state": 42,
            }
            for n, d, lr, rl in product(
                (100, 200),
                (2, 4),
                (0.03, 0.08),
                (1.0, 5.0),
            )
        ]

    raise ValueError(f"No hyperparameter grid defined for {model_family}")


def build_estimator(model_family: str, params: dict[str, Any]) -> Any:
    """Instantiate an unfitted Direct Multi-Output estimator for the given family.

    - Ridge Regression: Pipeline(StandardScaler, Ridge) — native multi-output (n, 14).
    - Random Forest Regressor: native multi-output RandomForestRegressor (n, 14).
    - XGBoost Regressor: MultiOutputRegressor(XGBRegressor) — 14 per-horizon direct models
      (avoiding experimental native XGBoost multi_strategy).
    """
    if model_family == "Ridge Regression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=params["alpha"])),
        ])

    if model_family == "Random Forest Regressor":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params.get("max_features", 1.0),
            random_state=params.get("random_state", 42),
            n_jobs=-1,
        )

    if model_family == "XGBoost Regressor":
        base_xgb = XGBRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            reg_lambda=params.get("reg_lambda", 1.0),
            random_state=params.get("random_state", 42),
            objective="reg:squarederror",
            n_jobs=1,
            verbosity=0,
        )
        return MultiOutputRegressor(base_xgb, n_jobs=1)

    raise ValueError(f"Unknown model family: {model_family}")


def predict_direct_baseline(
    daily_df: pd.DataFrame,
    eval_origin: str | pd.Timestamp,
    horizon: int,
    strategy: str,
    date_col: str = "date",
    target_col: str = "daily_delivered_revenue",
) -> np.ndarray:
    """Generate 14-day direct baseline predictions using strictly dates <= eval_origin.

    - naive: y_hat_{t+h} = y_t
    - seasonal_naive: y_hat_{t+h} = y_{t - 6 + ((h - 1) mod 7)}
    """
    origin_dt = pd.Timestamp(eval_origin).normalize()
    hist_df = daily_df[pd.to_datetime(daily_df[date_col]).dt.normalize() <= origin_dt].sort_values(date_col)
    hist = hist_df[target_col].to_numpy(dtype=float)

    if strategy == "naive":
        if len(hist) < 1:
            raise ValueError("Naive Forecast requires at least 1 historical value.")
        return np.full(horizon, float(hist[-1]), dtype=float)

    if strategy == "seasonal_naive":
        if len(hist) < 7:
            raise ValueError("Seasonal Naive Forecast requires at least 7 historical values.")
        last_week = hist[-7:]
        return np.array([float(last_week[(h - 1) % 7]) for h in range(1, horizon + 1)], dtype=float)

    raise ValueError(f"Unknown baseline strategy: {strategy}")


def evaluate_direct_across_folds(
    supervised_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_columns: Sequence[str],
    folds: Sequence[dict[str, Any]],
    model_name: str,
    params: dict[str, Any] | None = None,
    horizon: int = 14,
    daily_date_col: str = "date",
    daily_target_col: str = "daily_delivered_revenue",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate a baseline or Direct Multi-Output ML model across expanding folds."""
    if len(target_columns) != horizon:
        raise ValueError(f"Expected {horizon} target columns, got {len(target_columns)}.")
    if not set(target_columns).isdisjoint(set(feature_columns)):
        raise ValueError("Target columns must not appear in feature_columns.")

    fold_records: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []

    daily_lookup = daily_df.assign(
        _date_norm=pd.to_datetime(daily_df[daily_date_col]).dt.strftime("%Y-%m-%d")
    ).set_index("_date_norm")[daily_target_col].to_dict()

    for fold_info in folds:
        fold_id = int(fold_info["fold"])
        origin = str(fold_info["origin"])
        val_start = str(fold_info["val_start"])
        val_end = str(fold_info["val_end"])

        eval_rows = supervised_df[supervised_df["forecast_origin"] == origin]
        if len(eval_rows) != 1:
            raise ValueError(f"Expected exactly 1 row for forecast_origin={origin}, got {len(eval_rows)}.")

        target_dates = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=horizon, freq="D").strftime("%Y-%m-%d").tolist()
        if target_dates[0] != val_start or target_dates[-1] != val_end:
            raise ValueError(f"Fold {fold_id} target dates {target_dates[0]}..{target_dates[-1]} mismatch {val_start}..{val_end}.")

        y_true = eval_rows[list(target_columns)].to_numpy(dtype=float).ravel()
        # Cross-verify supervised targets against daily_df actuals
        expected_y = np.array([float(daily_lookup[d]) for d in target_dates], dtype=float)
        if not np.allclose(y_true, expected_y):
            raise ValueError(f"Target alignment mismatch at fold {fold_id} (origin={origin}).")

        if model_name in ("Naive Forecast", "Seasonal Naive Forecast"):
            strategy = "naive" if model_name == "Naive Forecast" else "seasonal_naive"
            train_rows = 0
            train_time_sec = 0.0
            t0 = time.perf_counter()
            y_pred = predict_direct_baseline(
                daily_df=daily_df,
                eval_origin=origin,
                horizon=horizon,
                strategy=strategy,
                date_col=daily_date_col,
                target_col=daily_target_col,
            )
            infer_time_sec = time.perf_counter() - t0
        else:
            if params is None:
                raise ValueError(f"params required for ML model {model_name}")
            train_mask = get_purged_train_mask(supervised_df["forecast_origin"], origin, horizon=horizon)
            train_slice = supervised_df.loc[train_mask]
            if len(train_slice) == 0:
                raise ValueError(f"No purged training samples available for origin={origin}")

            X_train = train_slice[list(feature_columns)]
            Y_train = train_slice[list(target_columns)].to_numpy(dtype=float)
            X_eval = eval_rows[list(feature_columns)]

            estimator = build_estimator(model_family=model_name, params=params)
            t0 = time.perf_counter()
            estimator.fit(X_train, Y_train)
            train_time_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = np.asarray(estimator.predict(X_eval), dtype=float).ravel()
            infer_time_sec = time.perf_counter() - t1
            train_rows = int(len(train_slice))

        if y_pred.shape != (horizon,):
            raise ValueError(f"Expected {horizon} predictions for {model_name}, got shape {y_pred.shape}.")

        metrics = compute_forecast_metrics(y_true, y_pred)
        fold_records.append(
            {
                "model_name": model_name,
                "fold": fold_id,
                "forecast_origin": origin,
                "target_start": val_start,
                "target_end": val_end,
                "train_rows": train_rows,
                "MAE": float(metrics["MAE"]),
                "RMSE": float(metrics["RMSE"]),
                "MAPE": float(metrics["MAPE"]),
                "mape_excluded_count": int(metrics["mape_excluded_count"]),
                "train_time_sec": float(train_time_sec),
                "inference_time_sec": float(infer_time_sec),
            }
        )

        for step, (tdate, yt, yp) in enumerate(zip(target_dates, y_true, y_pred), start=1):
            abs_err = float(abs(yt - yp))
            sq_err = float((yt - yp) ** 2)
            ape = float(100.0 * abs_err / abs(yt)) if yt != 0.0 else float("nan")
            pred_records.append(
                {
                    "model_name": model_name,
                    "forecast_origin": origin,
                    "target_date": tdate,
                    "horizon": step,
                    "fold": fold_id,
                    "actual_revenue": float(yt),
                    "predicted_revenue": float(yp),
                    "absolute_error": abs_err,
                    "squared_error": sq_err,
                    "absolute_percentage_error": ape,
                }
            )

    return pd.DataFrame(fold_records), pd.DataFrame(pred_records)


def summarize_predictions_overall(
    pred_df: pd.DataFrame,
    fold_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate overall MAE, RMSE, MAPE, and total timing across all folds/horizons."""
    rows: list[dict[str, Any]] = []
    for model_name, grp in pred_df.groupby("model_name", sort=False):
        m = compute_forecast_metrics(grp["actual_revenue"], grp["predicted_revenue"])
        f_grp = fold_df[fold_df["model_name"] == model_name]
        rows.append(
            {
                "model_name": model_name,
                "n_predictions": int(len(grp)),
                "MAE": float(m["MAE"]),
                "RMSE": float(m["RMSE"]),
                "MAPE": float(m["MAPE"]),
                "mape_excluded_count": int(m["mape_excluded_count"]),
                "mean_fold_MAE": float(f_grp["MAE"].mean()),
                "std_fold_MAE": float(f_grp["MAE"].std(ddof=1)) if len(f_grp) > 1 else 0.0,
                "total_train_time_sec": float(f_grp["train_time_sec"].sum()),
                "total_inference_time_sec": float(f_grp["inference_time_sec"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


def summarize_predictions_by_horizon(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Compute MAE, RMSE, and MAPE separately for each horizon h = 1..14."""
    rows: list[dict[str, Any]] = []
    for (model_name, h), grp in pred_df.groupby(["model_name", "horizon"], sort=True):
        m = compute_forecast_metrics(grp["actual_revenue"], grp["predicted_revenue"])
        rows.append(
            {
                "model_name": model_name,
                "horizon": int(h),
                "n_samples": int(len(grp)),
                "MAE": float(m["MAE"]),
                "RMSE": float(m["RMSE"]),
                "MAPE": float(m["MAPE"]),
                "mape_excluded_count": int(m["mape_excluded_count"]),
            }
        )
    return pd.DataFrame(rows)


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
    """Legacy one-step recursive evaluation retained for backward compatibility."""
    fold_records: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []

    for fold_info in folds:
        fold_id = int(fold_info["fold"])
        origin = fold_info["origin"]
        val_start = fold_info["val_start"]
        val_end = fold_info["val_end"]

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
