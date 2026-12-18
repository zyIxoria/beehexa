"""Production artifact loading and leakage-free 14-day forecasting service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import (
    DEFAULT_FORECAST_ORIGIN,
    FEATURE_METADATA_PATH,
    FORECAST_HORIZON,
    MODELS_PRODUCTION_DIR,
    TARGET_NAME,
)
from src.models.package_production_models import (
    DEPLOYABLE_MODELS,
    MODEL_FILENAMES,
    build_inference_features_for_origin,
)

EXPORT_COLUMNS: list[str] = [
    "forecast_origin",
    "forecast_date",
    "horizon",
    "model_name",
    "predicted_revenue_vnd",
    "target_name",
    "model_version",
]


class ModelArtifactNotFoundError(FileNotFoundError):
    """Raised when packaged production model artifacts or manifest are missing."""


def load_production_artifacts(
    models_dir: Path | str = MODELS_PRODUCTION_DIR,
    feature_meta_path: Path | str = FEATURE_METADATA_PATH,
) -> dict[str, Any]:
    """Load packaged production estimators and validate schema parity against feature_metadata.json."""
    m_dir = Path(models_dir)
    manifest_path = m_dir / "production_manifest.json"
    if not manifest_path.exists():
        raise ModelArtifactNotFoundError(
            f"Không tìm thấy manifest mô hình tại '{manifest_path}'. "
            "Hãy chạy: python -m src.models.package_production_models"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta_path = Path(feature_meta_path)
    if meta_path.exists():
        expected_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if list(manifest["feature_columns"]) != list(expected_meta["feature_columns"]):
            raise ValueError("Feature column order in production_manifest.json mismatches feature_metadata.json.")
        if int(manifest["horizon"]) != int(expected_meta["horizon"]):
            raise ValueError("Forecast horizon in production_manifest.json mismatches feature_metadata.json.")

    if "is_promo_period" in manifest["feature_columns"]:
        raise ValueError("Forbidden feature 'is_promo_period' found in production manifest.")

    estimators: dict[str, Any] = {}
    for model_name in DEPLOYABLE_MODELS:
        filename = manifest.get("models", {}).get(model_name, {}).get("artifact_file") or MODEL_FILENAMES[model_name]
        artifact_path = m_dir / filename
        if not artifact_path.exists():
            raise ModelArtifactNotFoundError(
                f"Thiếu tệp artifact mô hình '{artifact_path}'. "
                "Hãy chạy: python -m src.models.package_production_models"
            )
        estimators[model_name] = joblib.load(artifact_path)

    return {
        "manifest": manifest,
        "estimators": estimators,
    }


def get_valid_production_origins(
    daily_df: pd.DataFrame,
    manifest: dict[str, Any],
) -> list[str]:
    """Return post-training origins (>= 2025-12-18 up to max available date) free of target overlap."""
    train_origin_end = pd.Timestamp(manifest["train_origin_end"]).normalize()
    dates = pd.to_datetime(daily_df["date"]).dt.normalize()
    post_dates = sorted(dates[dates > train_origin_end].unique())
    return [pd.Timestamp(d).strftime("%Y-%m-%d") for d in post_dates]


def generate_14_day_forecast(
    daily_df: pd.DataFrame,
    forecast_origin: str | pd.Timestamp,
    model_name: str,
    artifacts: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate leakage-free 14-day direct forecast using a packaged production artifact."""
    manifest = artifacts["manifest"]
    estimators = artifacts["estimators"]

    if model_name not in estimators:
        raise ValueError(f"Unsupported model '{model_name}'. Available: {list(estimators.keys())}")

    origin_dt = pd.Timestamp(forecast_origin).normalize()
    train_origin_end = pd.Timestamp(manifest["train_origin_end"]).normalize()
    if origin_dt <= train_origin_end:
        raise ValueError(
            f"Origin {origin_dt.strftime('%Y-%m-%d')} nằm trong giai đoạn đã huấn luyện "
            f"(<= {train_origin_end.strftime('%Y-%m-%d')}). Vui lòng chọn gốc dự báo sau {train_origin_end.strftime('%Y-%m-%d')} "
            "(mặc định 2025-12-31) hoặc xem kết quả backtest ngoài mẫu tại trang Model Evaluation."
        )

    feature_cols: list[str] = list(manifest["feature_columns"])
    horizon = int(manifest.get("horizon", FORECAST_HORIZON))
    analysis_start_date = str(manifest.get("analysis_start_date", "2021-01-01"))

    X_row = build_inference_features_for_origin(
        daily_df=daily_df,
        forecast_origin=origin_dt,
        feature_columns=feature_cols,
        horizon=horizon,
        analysis_start_date=analysis_start_date,
    )

    estimator = estimators[model_name]
    raw_pred = np.asarray(estimator.predict(X_row.to_numpy(dtype=float)), dtype=float).ravel()
    if raw_pred.shape != (horizon,):
        raise ValueError(f"Expected {horizon} forecast steps, got shape {raw_pred.shape}.")
    if not np.isfinite(raw_pred).all():
        raise ValueError("Prediction output contains NaN or Infinity.")

    forecast_dates = [
        (origin_dt + pd.Timedelta(days=h)).strftime("%Y-%m-%d")
        for h in range(1, horizon + 1)
    ]
    origin_str = origin_dt.strftime("%Y-%m-%d")
    model_version = str(manifest.get("model_version", "unknown"))
    target_name = str(manifest.get("target_name", TARGET_NAME))

    export_df = pd.DataFrame(
        {
            "forecast_origin": [origin_str] * horizon,
            "forecast_date": forecast_dates,
            "horizon": list(range(1, horizon + 1)),
            "model_name": [model_name] * horizon,
            "predicted_revenue_vnd": np.round(raw_pred, 2),
            "target_name": [target_name] * horizon,
            "model_version": [model_version] * horizon,
        }
    )[EXPORT_COLUMNS]

    summary = {
        "forecast_origin": origin_str,
        "forecast_start": forecast_dates[0],
        "forecast_end": forecast_dates[-1],
        "model_name": model_name,
        "model_version": model_version,
        "total_14d_vnd": float(raw_pred.sum()),
        "mean_daily_vnd": float(raw_pred.mean()),
        "max_day_date": forecast_dates[int(np.argmax(raw_pred))],
        "max_day_vnd": float(np.max(raw_pred)),
        "min_day_date": forecast_dates[int(np.argmin(raw_pred))],
        "min_day_vnd": float(np.min(raw_pred)),
    }
    return export_df, summary


def build_export_csv_bytes(forecast_df: pd.DataFrame) -> bytes:
    """Validate required CSV schema and return UTF-8 encoded CSV bytes."""
    missing = [c for c in EXPORT_COLUMNS if c not in forecast_df.columns]
    if missing:
        raise ValueError(f"Forecast dataframe missing export columns: {missing}")
    if "actual_revenue" in forecast_df.columns:
        raise ValueError("Export dataframe must not inject actual_revenue for unlabelled forecast dates.")
    return forecast_df[EXPORT_COLUMNS].to_csv(index=False).encode("utf-8")
