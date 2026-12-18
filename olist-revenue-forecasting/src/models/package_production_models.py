"""Package frozen Validation-selected models as production inference artifacts for Task 09.

Strictly reuses the research feature schema (`47` inputs), preprocessing pipelines
(`Pipeline(StandardScaler, Ridge)` for Ridge), and frozen hyperparameters from
`results/model_evaluation/model_configurations.json`. Saves artifacts separately
under `models/production/` without touching `data/synthetic/` or `results/model_evaluation/`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from src.features.build_features import (
    DEFAULT_DIRECT_LAGS,
    DEFAULT_WINDOWS,
    build_direct_lag_features,
    build_direct_rolling_features,
    build_future_horizon_calendar_features,
    build_origin_calendar_features,
    build_trend_momentum_features,
)
from src.models.train_models import build_estimator

PRODUCTION_MODEL_VERSION = "novacommerce-v2-prod-1.0.0"

DEPLOYABLE_MODELS: tuple[str, ...] = (
    "XGBoost Regressor",
    "Ridge Regression",
    "Random Forest Regressor",
)

MODEL_FILENAMES: dict[str, str] = {
    "XGBoost Regressor": "xgboost_regressor.joblib",
    "Ridge Regression": "ridge_regression.joblib",
    "Random Forest Regressor": "random_forest_regressor.joblib",
}


def build_inference_features_for_origin(
    daily_df: pd.DataFrame,
    forecast_origin: str | pd.Timestamp,
    feature_columns: Sequence[str],
    horizon: int = 14,
    analysis_start_date: str | pd.Timestamp = "2021-01-01",
    date_col: str = "date",
    target_col: str = "daily_delivered_revenue",
) -> pd.DataFrame:
    """Build exact 1x47 inference feature vector for `forecast_origin` using strictly dates <= origin."""
    if daily_df is None or len(daily_df) == 0:
        raise ValueError("Input daily revenue dataframe is empty.")
    if date_col not in daily_df.columns or target_col not in daily_df.columns:
        raise ValueError(f"Input dataframe must contain '{date_col}' and '{target_col}'.")
    if "is_promo_period" in feature_columns:
        raise ValueError("Forbidden feature 'is_promo_period' detected in feature_columns.")

    origin_dt = pd.Timestamp(forecast_origin).normalize()
    work = daily_df[[date_col, target_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce").dt.normalize()
    if work[date_col].isna().any():
        raise ValueError("Input dataframe contains invalid dates.")

    work = work.sort_values(date_col).reset_index(drop=True)
    if work[date_col].duplicated().any():
        raise ValueError("Input dataframe contains duplicate dates.")

    # Strict temporal boundary: exclude any rows after forecast_origin
    hist = work[work[date_col] <= origin_dt].copy()
    if len(hist) == 0 or hist[date_col].max() != origin_dt:
        raise ValueError(
            f"Forecast origin {origin_dt.strftime('%Y-%m-%d')} not found in historical series up to origin."
        )
    if len(hist) < 28:
        raise ValueError(f"At least 28 continuous days up to origin are required, got {len(hist)}.")

    expected_dates = pd.date_range(hist[date_col].min(), hist[date_col].max(), freq="D")
    if len(hist) != len(expected_dates) or not (hist[date_col] == expected_dates).all():
        raise ValueError("Historical daily series up to forecast_origin contains missing calendar dates.")

    if hist[target_col].isna().any():
        raise ValueError("Historical daily series contains missing target values.")
    if (hist[target_col].astype(float) < 0).any():
        raise ValueError("Historical daily series contains negative revenue values.")

    hist_indexed = hist.set_index(date_col)
    series = hist_indexed[target_col].astype(float)

    origin_cal_df = build_origin_calendar_features(hist_indexed.index)
    future_cal_df = build_future_horizon_calendar_features(hist_indexed.index, horizon=horizon)
    lag_df = build_direct_lag_features(series, lags=DEFAULT_DIRECT_LAGS)
    roll_df = build_direct_rolling_features(series, windows=DEFAULT_WINDOWS)
    trend_df = build_trend_momentum_features(series, roll_df, analysis_start_date=analysis_start_date)

    all_feats = pd.concat([origin_cal_df, future_cal_df, lag_df, roll_df, trend_df], axis=1)
    missing_cols = [c for c in feature_columns if c not in all_feats.columns]
    if missing_cols:
        raise ValueError(f"Missing expected feature columns: {missing_cols}")

    row_df = all_feats.loc[[origin_dt], list(feature_columns)].copy()
    arr = row_df.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values computed in feature vector at origin {origin_dt.strftime('%Y-%m-%d')}.")
    return row_df


def package_production_models(
    project_root: Path | str,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Fit frozen Validation-selected configurations on full history through 2025-12-31 and save artifacts."""
    root = Path(project_root)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    feat_meta = json.loads((root / cfg["data_paths"]["features_dir"] / "feature_metadata.json").read_text(encoding="utf-8"))
    model_configs = json.loads((root / "results" / "model_evaluation" / "model_configurations.json").read_text(encoding="utf-8"))
    supervised_df = pd.read_csv(root / cfg["data_paths"]["features_dir"] / "supervised_features.csv")

    feature_cols: list[str] = list(feat_meta["feature_columns"])
    target_cols: list[str] = list(feat_meta["target_columns"])
    horizon = int(cfg["forecast_horizon"])

    if len(feature_cols) != 47 or len(target_cols) != horizon:
        raise ValueError(f"Unexpected schema: features={len(feature_cols)}, targets={len(target_cols)}, horizon={horizon}")
    if "is_promo_period" in feature_cols:
        raise ValueError("Forbidden feature 'is_promo_period' present in feature_metadata.json")

    X_full = supervised_df[feature_cols].to_numpy(dtype=float)
    Y_full = supervised_df[target_cols].to_numpy(dtype=float)

    out_path = Path(output_dir) if output_dir is not None else root / "models" / "production"
    out_path.mkdir(parents=True, exist_ok=True)

    # Sort validation ranking from saved validation summary (selection strictly via Validation MAE)
    val_sum = pd.read_csv(root / "results" / "model_evaluation" / "validation_summary.csv")
    val_ml = val_sum[val_sum["model_name"].isin(DEPLOYABLE_MODELS)].sort_values("MAE")
    default_model = str(val_ml.iloc[0]["model_name"])

    saved_models: dict[str, Any] = {}
    for model_name in DEPLOYABLE_MODELS:
        params = dict(model_configs[model_name]["params"])
        est = build_estimator(model_name, params)
        est.fit(X_full, Y_full)

        artifact_file = out_path / MODEL_FILENAMES[model_name]
        joblib.dump(est, artifact_file)
        saved_models[model_name] = {
            "artifact_file": MODEL_FILENAMES[model_name],
            "params": params,
            "multi_output_strategy": model_configs[model_name]["multi_output_strategy"],
            "val_MAE": float(model_configs[model_name]["val_MAE"]),
            "has_scaler_pipeline": model_name == "Ridge Regression",
        }

    manifest = {
        "model_version": PRODUCTION_MODEL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": cfg["dataset_name"],
        "target_name": cfg["target_column"],
        "currency": cfg["currency"],
        "horizon": horizon,
        "analysis_start_date": cfg["analysis_start_date"],
        "analysis_end_date": cfg["analysis_end_date"],
        "default_model": default_model,
        "selection_basis": "Validation MAE across 26 expanding folds (2024-01-04..2025-01-01)",
        "train_n_samples": int(len(supervised_df)),
        "train_origin_start": str(supervised_df["forecast_origin"].min()),
        "train_origin_end": str(supervised_df["forecast_origin"].max()),
        "train_target_end": cfg["analysis_end_date"],
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "target_columns": target_cols,
        "models": saved_models,
    }
    manifest_path = out_path / "production_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Package production forecasting artifacts for NovaCommerce V2.")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args()
    manifest = package_production_models(args.project_root)
    print(f"Packaged {len(manifest['models'])} production models ({manifest['model_version']})")
    print(f"Default model (Validation #1): {manifest['default_model']}")
    print(f"Train samples: {manifest['train_n_samples']} ({manifest['train_origin_start']} .. {manifest['train_origin_end']})")


if __name__ == "__main__":
    main()
