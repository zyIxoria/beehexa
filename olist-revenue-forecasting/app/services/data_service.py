"""Read-only data and frozen research results loader for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import (
    ANALYSIS_RESULTS_DIR,
    CONFIG_PATH,
    DAILY_REVENUE_PATH,
    DATA_RAW_DIR,
    EVAL_RESULTS_DIR,
    FEATURE_METADATA_PATH,
)


def load_project_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load frozen `config.json`."""
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_feature_metadata(meta_path: Path = FEATURE_METADATA_PATH) -> dict[str, Any]:
    """Load `feature_metadata.json` containing ordered 47 features and 14 target columns."""
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_daily_revenue(path: Path = DAILY_REVENUE_PATH) -> pd.DataFrame:
    """Load validated daily_delivered_revenue time series (1,826 days, 2021-2025)."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)


def load_dataset_overview_stats(
    raw_dir: Path = DATA_RAW_DIR,
    daily_path: Path = DAILY_REVENUE_PATH,
) -> dict[str, Any]:
    """Compute real overview statistics directly from NovaCommerce V2 CSVs (no hardcoded guesses)."""
    daily_df = load_daily_revenue(daily_path)
    products_df = pd.read_csv(raw_dir / "synthetic_products.csv", usecols=["product_id", "category"])
    orders_df = pd.read_csv(
        raw_dir / "synthetic_orders.csv",
        usecols=["order_id", "order_status", "payment_status", "is_promo_period"],
    )
    items_df = pd.read_csv(raw_dir / "synthetic_order_items.csv", usecols=["order_id"])

    return {
        "total_revenue_vnd": float(daily_df["daily_delivered_revenue"].sum()),
        "mean_daily_revenue_vnd": float(daily_df["daily_delivered_revenue"].mean()),
        "median_daily_revenue_vnd": float(daily_df["daily_delivered_revenue"].median()),
        "n_days": int(len(daily_df)),
        "date_start": daily_df["date"].min().strftime("%Y-%m-%d"),
        "date_end": daily_df["date"].max().strftime("%Y-%m-%d"),
        "total_orders": int(len(orders_df)),
        "delivered_paid_orders": int(
            ((orders_df["order_status"] == "delivered") & (orders_df["payment_status"] == "paid")).sum()
        ),
        "total_order_items": int(len(items_df)),
        "n_skus": int(len(products_df)),
        "n_categories": int(products_df["category"].nunique()),
        "zero_revenue_days": int((daily_df["daily_delivered_revenue"] == 0).sum()),
    }


def load_evaluation_artifacts(eval_dir: Path = EVAL_RESULTS_DIR) -> dict[str, Any]:
    """Load strictly frozen Task 06 Validation & Test metrics without recomputing or altering them."""
    return {
        "validation_summary": pd.read_csv(eval_dir / "validation_summary.csv"),
        "test_summary": pd.read_csv(eval_dir / "test_summary.csv"),
        "validation_by_horizon": pd.read_csv(eval_dir / "validation_metrics_by_horizon.csv"),
        "test_by_horizon": pd.read_csv(eval_dir / "test_metrics_by_horizon.csv"),
        "test_predictions": pd.read_csv(eval_dir / "test_predictions.csv"),
        "model_configurations": json.loads((eval_dir / "model_configurations.json").read_text(encoding="utf-8")),
        "training_summary": json.loads((eval_dir / "training_summary.json").read_text(encoding="utf-8")),
    }


def load_analysis_artifacts(analysis_dir: Path = ANALYSIS_RESULTS_DIR) -> dict[str, pd.DataFrame]:
    """Load strictly frozen Task 07 & Task 08 analysis tables."""
    names = [
        "test_error_metrics_by_model",
        "test_error_by_window",
        "test_error_by_weekday",
        "test_error_by_promo_status",
        "test_error_by_horizon",
        "baseline_improvement",
        "window_stability_summary",
        "permutation_importance_comparison",
        "ridge_coefficients_by_horizon",
        "random_forest_feature_importance",
        "xgboost_feature_importance",
    ]
    return {name: pd.read_csv(analysis_dir / f"{name}.csv") for name in names}
