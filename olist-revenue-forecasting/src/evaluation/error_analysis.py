"""Post-hoc error analysis, model interpretation, and generalization checks for Task 07.

This module strictly consumes frozen Task 06 artifacts (`results/model_evaluation/*`)
and pre-Test training slices (`get_purged_train_mask`) without re-tuning
hyperparameters, altering Task 06 results, or leaking Test labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.stattools import acf

from src.evaluation.metrics import compute_forecast_metrics
from src.features.build_features import get_purged_train_mask
from src.models.train_models import build_estimator

WEEKDAY_NAMES = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday",
}

ML_MODELS = [
    "Ridge Regression",
    "Random Forest Regressor",
    "XGBoost Regressor",
]

ALL_MODELS = [
    "Naive Forecast",
    "Seasonal Naive Forecast",
    "Ridge Regression",
    "Random Forest Regressor",
    "XGBoost Regressor",
]


def load_task06_artifacts(
    project_root: Path | str,
    config_path: Path | str | None = None,
    eval_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load frozen modeling evaluation outputs, feature metadata, config, and order promo flags."""
    root = Path(project_root)
    cfg_file = Path(config_path) if config_path is not None else root / "config.json"
    cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
    data_paths = cfg.get("data_paths", {})

    eval_path = Path(eval_dir) if eval_dir is not None else root / "results" / "model_evaluation"
    feat_dir = root / data_paths.get("features_dir", "data/synthetic/features")
    raw_dir = root / data_paths.get("raw_dir", "data/synthetic/raw")
    proc_dir = root / data_paths.get("processed_dir", "data/synthetic/processed")

    val_pred = pd.read_csv(eval_path / "validation_predictions.csv")
    test_pred = pd.read_csv(eval_path / "test_predictions.csv")
    val_summary = pd.read_csv(eval_path / "validation_summary.csv")
    test_summary = pd.read_csv(eval_path / "test_summary.csv")
    val_by_fold = pd.read_csv(eval_path / "validation_metrics_by_fold.csv")
    test_by_window = pd.read_csv(eval_path / "test_metrics_by_window.csv")
    val_by_horizon = pd.read_csv(eval_path / "validation_metrics_by_horizon.csv")
    test_by_horizon = pd.read_csv(eval_path / "test_metrics_by_horizon.csv")
    model_configs = json.loads((eval_path / "model_configurations.json").read_text(encoding="utf-8"))

    supervised_df = pd.read_csv(feat_dir / "supervised_features.csv")
    feature_meta = json.loads((feat_dir / "feature_metadata.json").read_text(encoding="utf-8"))
    daily_rev = pd.read_csv(proc_dir / "daily_delivered_revenue.csv")

    orders = pd.read_csv(
        raw_dir / "synthetic_orders.csv",
        usecols=["order_date", "is_promo_period"],
    )
    promo_daily = (
        orders.groupby("order_date", as_index=False)["is_promo_period"]
        .max()
        .rename(columns={"order_date": "target_date"})
    )

    return {
        "config": cfg,
        "val_predictions": val_pred,
        "test_predictions": test_pred,
        "val_summary": val_summary,
        "test_summary": test_summary,
        "val_by_fold": val_by_fold,
        "test_by_window": test_by_window,
        "val_by_horizon": val_by_horizon,
        "test_by_horizon": test_by_horizon,
        "model_configurations": model_configs,
        "supervised_df": supervised_df,
        "feature_metadata": feature_meta,
        "daily_revenue": daily_rev,
        "promo_daily": promo_daily,
    }


def audit_task06_artifacts(artifacts: dict[str, Any]) -> dict[str, Any]:
    """Verify integrity, alignment, zero duplicates, and metric consistency of Task 06 outputs."""
    val_pred = artifacts["val_predictions"]
    test_pred = artifacts["test_predictions"]
    val_sum = artifacts["val_summary"]
    test_sum = artifacts["test_summary"]
    meta = artifacts["feature_metadata"]

    audit: dict[str, Any] = {
        "promo_in_features": "is_promo_period" in meta["feature_columns"],
        "n_features": len(meta["feature_columns"]),
        "n_horizons": len(meta["target_columns"]),
        "splits": {},
    }

    for split_name, pred_df, sum_df in [
        ("validation", val_pred, val_sum),
        ("test", test_pred, test_sum),
    ]:
        models = sorted(pred_df["model_name"].unique().tolist())
        if len(models) != 5:
            raise ValueError(f"Expected 5 models in {split_name}, got {models}")
        dups = int(pred_df.duplicated(subset=["model_name", "forecast_origin", "target_date"]).sum())
        if dups != 0:
            raise ValueError(f"Duplicate predictions detected in {split_name}: {dups}")

        ref_keys = (
            pred_df[pred_df["model_name"] == models[0]][["forecast_origin", "target_date", "horizon"]]
            .sort_values(["forecast_origin", "target_date"])
            .reset_index(drop=True)
        )
        max_mae_diff = 0.0
        max_rmse_diff = 0.0
        max_mape_diff = 0.0

        for m in models:
            sub = pred_df[pred_df["model_name"] == m]
            cur_keys = (
                sub[["forecast_origin", "target_date", "horizon"]]
                .sort_values(["forecast_origin", "target_date"])
                .reset_index(drop=True)
            )
            if not ref_keys.equals(cur_keys):
                raise ValueError(f"Prediction dates mismatch for {m} in {split_name}")

            rec = compute_forecast_metrics(sub["actual_revenue"], sub["predicted_revenue"])
            saved = sum_df[sum_df["model_name"] == m].iloc[0]
            max_mae_diff = max(max_mae_diff, abs(rec["MAE"] - float(saved["MAE"])))
            max_rmse_diff = max(max_rmse_diff, abs(rec["RMSE"] - float(saved["RMSE"])))
            max_mape_diff = max(max_mape_diff, abs(rec["MAPE"] - float(saved["MAPE"])))

        if max(max_mae_diff, max_rmse_diff, max_mape_diff) > 1e-3:
            raise ValueError(f"Metric mismatch in {split_name}: max diff exceeded 1e-3")

        audit["splits"][split_name] = {
            "n_rows": int(len(pred_df)),
            "n_per_model": int(len(ref_keys)),
            "duplicates": dups,
            "max_mae_diff": float(max_mae_diff),
            "max_rmse_diff": float(max_rmse_diff),
            "max_mape_diff": float(max_mape_diff),
        }

    return audit


def enrich_predictions(pred_df: pd.DataFrame, promo_daily: pd.DataFrame) -> pd.DataFrame:
    """Attach signed error, weekday metadata, and target-date promo flag for post-hoc slicing."""
    df = pred_df.copy()
    target_dt = pd.to_datetime(df["target_date"])
    df["signed_error"] = df["predicted_revenue"].astype(float) - df["actual_revenue"].astype(float)
    df["pct_error"] = np.where(
        df["actual_revenue"] > 0,
        (df["signed_error"] / df["actual_revenue"]) * 100.0,
        np.nan,
    )
    df["abs_error"] = df["signed_error"].abs()
    df["is_underprediction"] = (df["signed_error"] < 0).astype(int)
    df["is_overprediction"] = (df["signed_error"] > 0).astype(int)
    df["weekday_idx"] = target_dt.dt.day_of_week
    df["weekday_name"] = df["weekday_idx"].map(WEEKDAY_NAMES)
    df = df.merge(promo_daily[["target_date", "is_promo_period"]], on="target_date", how="left")
    if df["is_promo_period"].isna().any():
        raise ValueError("Missing promo status after merging by target_date")
    df["is_promo_period"] = df["is_promo_period"].astype(int)
    df["promo_label"] = np.where(df["is_promo_period"] == 1, "Promo", "Non-Promo")
    return df


def _summarize_slice(sub: pd.DataFrame) -> dict[str, Any]:
    metrics = compute_forecast_metrics(sub["actual_revenue"], sub["predicted_revenue"])
    signed = sub["signed_error"].to_numpy(dtype=float)
    abs_err = sub["abs_error"].to_numpy(dtype=float)
    under = signed[signed < 0]
    over = signed[signed > 0]
    return {
        "n_predictions": int(len(sub)),
        "actual_mean": float(sub["actual_revenue"].mean()),
        "actual_median": float(sub["actual_revenue"].median()),
        "actual_max": float(sub["actual_revenue"].max()),
        "pred_mean": float(sub["predicted_revenue"].mean()),
        "MAE": float(metrics["MAE"]),
        "RMSE": float(metrics["RMSE"]),
        "MAPE": float(metrics["MAPE"]),
        "sMAPE": float(metrics["sMAPE"]),
        "MedianAE": float(np.median(abs_err)),
        "MaxAE": float(np.max(abs_err)),
        "ME": float(np.mean(signed)),
        "MPE": float(np.nanmean(sub["pct_error"].to_numpy(dtype=float))),
        "Underpredict_Count": int((signed < 0).sum()),
        "Overpredict_Count": int((signed > 0).sum()),
        "Underpredict_Rate_Pct": float((signed < 0).mean() * 100.0),
        "Overpredict_Rate_Pct": float((signed > 0).mean() * 100.0),
        "Underpredict_Mean_Magnitude": float(np.abs(under).mean()) if len(under) > 0 else 0.0,
        "Overpredict_Mean_Magnitude": float(over.mean()) if len(over) > 0 else 0.0,
        "Underpredict_Total_VND": float(np.abs(under).sum()),
        "Overpredict_Total_VND": float(over.sum()),
    }


def compute_test_error_summary(enriched_test: pd.DataFrame) -> pd.DataFrame:
    """Compute overall Test error metrics and directional bias by model."""
    rows = []
    for model_name in ALL_MODELS:
        sub = enriched_test[enriched_test["model_name"] == model_name]
        row = {"model_name": model_name}
        row.update(_summarize_slice(sub))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


def compute_error_by_group(enriched_test: pd.DataFrame, group_type: str) -> pd.DataFrame:
    """Compute Test error breakdown by window, weekday, promo_status, or horizon."""
    rows = []
    if group_type == "window":
        for model_name in ALL_MODELS:
            for win, sub in enriched_test[enriched_test["model_name"] == model_name].groupby("window", sort=True):
                row = {
                    "model_name": model_name,
                    "window": int(win),
                    "forecast_origin": str(sub["forecast_origin"].iloc[0]),
                    "target_start": str(sub["target_date"].min()),
                    "target_end": str(sub["target_date"].max()),
                    "promo_days": int(sub["is_promo_period"].sum()),
                }
                row.update(_summarize_slice(sub))
                rows.append(row)
        return pd.DataFrame(rows).sort_values(["window", "MAE"]).reset_index(drop=True)

    if group_type == "weekday":
        for model_name in ALL_MODELS:
            for wd_idx, sub in enriched_test[enriched_test["model_name"] == model_name].groupby("weekday_idx", sort=True):
                row = {
                    "model_name": model_name,
                    "weekday_idx": int(wd_idx),
                    "weekday_name": WEEKDAY_NAMES[int(wd_idx)],
                }
                row.update(_summarize_slice(sub))
                rows.append(row)
        return pd.DataFrame(rows).sort_values(["weekday_idx", "MAE"]).reset_index(drop=True)

    if group_type == "promo_status":
        for model_name in ALL_MODELS:
            for flag, sub in enriched_test[enriched_test["model_name"] == model_name].groupby("is_promo_period", sort=True):
                row = {
                    "model_name": model_name,
                    "is_promo_period": int(flag),
                    "promo_label": "Promo" if int(flag) == 1 else "Non-Promo",
                }
                row.update(_summarize_slice(sub))
                rows.append(row)
        return pd.DataFrame(rows).sort_values(["is_promo_period", "MAE"]).reset_index(drop=True)

    if group_type == "horizon":
        for model_name in ALL_MODELS:
            for h, sub in enriched_test[enriched_test["model_name"] == model_name].groupby("horizon", sort=True):
                row = {
                    "model_name": model_name,
                    "horizon": int(h),
                }
                row.update(_summarize_slice(sub))
                rows.append(row)
        return pd.DataFrame(rows).sort_values(["horizon", "MAE"]).reset_index(drop=True)

    raise ValueError(f"Unsupported group_type: {group_type}")


def _build_feature_to_group_map(feature_meta: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group_name, cols in feature_meta["feature_groups"].items():
        for col in cols:
            mapping[col] = group_name
    return mapping


def get_pre_test_training_slice(
    supervised_df: pd.DataFrame,
    feature_meta: dict[str, Any],
    eval_origin: str,
    horizon: int = 14,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return strictly purged pre-Test (X_train, Y_train, train_df) for model inspection."""
    origins = pd.to_datetime(supervised_df["forecast_origin"])
    mask = get_purged_train_mask(origins, eval_origin=eval_origin, horizon=horizon)
    train_df = supervised_df.loc[mask].copy().reset_index(drop=True)
    feat_cols = feature_meta["feature_columns"]
    target_cols = feature_meta["target_columns"]
    X_train = train_df[feat_cols].to_numpy(dtype=float)
    Y_train = train_df[target_cols].to_numpy(dtype=float)
    return X_train, Y_train, train_df


def fit_frozen_pretest_estimators(
    supervised_df: pd.DataFrame,
    feature_meta: dict[str, Any],
    model_configs: dict[str, Any],
    eval_origin: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Refit Ridge, Random Forest, and XGBoost on purged pre-Test training data with frozen hyperparameters."""
    X_train, Y_train, train_df = get_pre_test_training_slice(
        supervised_df=supervised_df,
        feature_meta=feature_meta,
        eval_origin=eval_origin,
        horizon=int(feature_meta.get("horizon", 14)),
    )
    fitted: dict[str, Any] = {}
    for model_name in ML_MODELS:
        params = model_configs[model_name]["params"]
        est = build_estimator(model_name, params)
        est.fit(X_train, Y_train)
        fitted[model_name] = est
    return fitted, train_df


def extract_ridge_coefficients_by_horizon(
    ridge_estimator: Any,
    feature_meta: dict[str, Any],
) -> pd.DataFrame:
    """Extract standardized Ridge coefficients per horizon h=1..14 and aggregate summary."""
    feat_cols = feature_meta["feature_columns"]
    group_map = _build_feature_to_group_map(feature_meta)
    coef_matrix = np.asarray(ridge_estimator.named_steps["model"].coef_, dtype=float)
    if coef_matrix.shape != (14, len(feat_cols)):
        raise ValueError(f"Unexpected Ridge coef shape: {coef_matrix.shape}")

    rows = []
    for j, feat in enumerate(feat_cols):
        coefs = coef_matrix[:, j]
        row: dict[str, Any] = {
            "feature": feat,
            "feature_group": group_map[feat],
            "mean_abs_coef": float(np.mean(np.abs(coefs))),
            "mean_signed_coef": float(np.mean(coefs)),
            "std_coef": float(np.std(coefs, ddof=1)),
            "min_coef": float(np.min(coefs)),
            "max_coef": float(np.max(coefs)),
        }
        for h_idx in range(14):
            row[f"coef_h{h_idx + 1:02d}"] = float(coefs[h_idx])
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("mean_abs_coef", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def extract_rf_feature_importance(
    rf_estimator: Any,
    feature_meta: dict[str, Any],
    supervised_df: pd.DataFrame | None = None,
    model_configs: dict[str, Any] | None = None,
    val_first_origin: str | None = None,
    val_last_origin: str | None = None,
) -> pd.DataFrame:
    """Extract Random Forest impurity importance and fixed pre-Validation permutation importance.

    Note on scope (Option A): `val_perm_importance_mae` fits a single fixed pre-Validation RF
    (`origin <= val_first_origin - horizon`) and permutes features across daily Validation origins
    `[val_first_origin, val_last_origin]`. It does NOT represent expanding-fold stability across all
    26 folds, and `time_idx` saturates near 0 when all Validation origins lie past the training ceiling.
    """
    feat_cols = feature_meta["feature_columns"]
    group_map = _build_feature_to_group_map(feature_meta)
    imp = np.asarray(rf_estimator.feature_importances_, dtype=float)
    if imp.shape != (len(feat_cols),):
        raise ValueError(f"Unexpected RF importance shape: {imp.shape}")

    perm_mean = np.full(len(feat_cols), np.nan)
    perm_std = np.full(len(feat_cols), np.nan)
    if supervised_df is not None and model_configs is not None:
        if val_first_origin is None or val_last_origin is None:
            raise ValueError("val_first_origin and val_last_origin are required to compute Validation permutation importance.")
        horizon = int(feature_meta.get("horizon", 14))
        origins = pd.to_datetime(supervised_df["forecast_origin"])
        pre_val_mask = get_purged_train_mask(origins, eval_origin=val_first_origin, horizon=horizon)
        val_eval_mask = (origins >= pd.Timestamp(val_first_origin)) & (origins <= pd.Timestamp(val_last_origin))
        target_cols = feature_meta["target_columns"]
        rf_pre_val = build_estimator("Random Forest Regressor", model_configs["Random Forest Regressor"]["params"])
        rf_pre_val.fit(
            supervised_df.loc[pre_val_mask, feat_cols].to_numpy(dtype=float),
            supervised_df.loc[pre_val_mask, target_cols].to_numpy(dtype=float),
        )
        perm = permutation_importance(
            rf_pre_val,
            supervised_df.loc[val_eval_mask, feat_cols].to_numpy(dtype=float),
            supervised_df.loc[val_eval_mask, target_cols].to_numpy(dtype=float),
            scoring="neg_mean_absolute_error",
            n_repeats=15,
            random_state=42,
        )
        perm_mean = perm.importances_mean
        perm_std = perm.importances_std

    df = pd.DataFrame(
        {
            "feature": feat_cols,
            "feature_group": [group_map[f] for f in feat_cols],
            "impurity_importance": imp,
            "impurity_share_pct": imp * 100.0,
            "val_perm_importance_mae": perm_mean,
            "val_perm_importance_std": perm_std,
        }
    ).sort_values("impurity_importance", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def extract_xgb_feature_importance(
    xgb_estimator: Any,
    feature_meta: dict[str, Any],
) -> pd.DataFrame:
    """Extract XGBoost gain-based feature importance across all 14 horizon estimators."""
    feat_cols = feature_meta["feature_columns"]
    group_map = _build_feature_to_group_map(feature_meta)
    estimators = xgb_estimator.estimators_
    if len(estimators) != 14:
        raise ValueError(f"Expected 14 horizon estimators for XGBoost, got {len(estimators)}")

    imp_matrix = np.vstack([np.asarray(est.feature_importances_, dtype=float) for est in estimators])
    if imp_matrix.shape != (14, len(feat_cols)):
        raise ValueError(f"Unexpected XGB importance matrix shape: {imp_matrix.shape}")

    rows = []
    for j, feat in enumerate(feat_cols):
        vals = imp_matrix[:, j]
        row: dict[str, Any] = {
            "feature": feat,
            "feature_group": group_map[feat],
            "mean_importance": float(np.mean(vals)),
            "mean_importance_pct": float(np.mean(vals) * 100.0),
            "std_importance": float(np.std(vals, ddof=1)),
            "min_importance": float(np.min(vals)),
            "max_importance": float(np.max(vals)),
        }
        for h_idx in range(14):
            row[f"imp_h{h_idx + 1:02d}"] = float(vals[h_idx])
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("mean_importance", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def extract_all_models_permutation_importance(
    supervised_df: pd.DataFrame,
    feature_meta: dict[str, Any],
    model_configs: dict[str, Any],
    val_first_origin: str,
    val_last_origin: str,
    n_repeats: int = 15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute unified MAE-based Validation permutation importance for Ridge, RF, and XGBoost.

    Each model (including Ridge's Pipeline StandardScaler) is fit strictly on purged
    pre-Validation data (`origin <= val_first_origin - horizon`) and evaluated on the
    exact same daily Validation origins `[val_first_origin, val_last_origin]`, never
    touching Test data. Reflects fixed-model sensitivity on 2024 origins (Option A)
    rather than causal effect or 26-fold expanding stability.
    """
    feat_cols = feature_meta["feature_columns"]
    target_cols = feature_meta["target_columns"]
    group_map = _build_feature_to_group_map(feature_meta)
    horizon = int(feature_meta.get("horizon", 14))

    origins = pd.to_datetime(supervised_df["forecast_origin"])
    pre_val_mask = get_purged_train_mask(origins, eval_origin=val_first_origin, horizon=horizon)
    val_eval_mask = (origins >= pd.Timestamp(val_first_origin)) & (origins <= pd.Timestamp(val_last_origin))

    X_train = supervised_df.loc[pre_val_mask, feat_cols].to_numpy(dtype=float)
    Y_train = supervised_df.loc[pre_val_mask, target_cols].to_numpy(dtype=float)
    X_val = supervised_df.loc[val_eval_mask, feat_cols].to_numpy(dtype=float)
    Y_val = supervised_df.loc[val_eval_mask, target_cols].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    for model_name in ML_MODELS:
        est = build_estimator(model_name, model_configs[model_name]["params"])
        est.fit(X_train, Y_train)
        base_pred = est.predict(X_val)
        baseline_mae = float(mean_absolute_error(Y_val, base_pred))

        perm = permutation_importance(
            est,
            X_val,
            Y_val,
            scoring="neg_mean_absolute_error",
            n_repeats=n_repeats,
            random_state=random_state,
        )
        perm_mean = np.asarray(perm.importances_mean, dtype=float)
        perm_std = np.asarray(perm.importances_std, dtype=float)

        order = np.argsort(-perm_mean, kind="mergesort")
        ranks = np.empty(len(feat_cols), dtype=int)
        ranks[order] = np.arange(1, len(feat_cols) + 1)

        for j, feat in enumerate(feat_cols):
            imp_mae = float(perm_mean[j])
            rows.append(
                {
                    "model": model_name,
                    "feature": feat,
                    "feature_group": group_map[feat],
                    "baseline_mae_VND": baseline_mae,
                    "permuted_mae_mean_VND": baseline_mae + imp_mae,
                    "val_perm_importance_mae": imp_mae,
                    "val_perm_importance_std": float(perm_std[j]),
                    "n_repeats": int(n_repeats),
                    "rank": int(ranks[j]),
                }
            )

    return pd.DataFrame(rows).sort_values(["model", "rank"]).reset_index(drop=True)


def compute_test_residual_acf(
    enriched_test: pd.DataFrame,
    models: tuple[str, ...] = ("XGBoost Regressor", "Ridge Regression"),
    horizon: int = 1,
    max_lag: int = 8,
) -> pd.DataFrame:
    """Compute residual ACF on fixed-horizon origin-ordered Test series (no cross-origin mixing)."""
    rows: list[dict[str, Any]] = []
    for model_name in models:
        sub = (
            enriched_test[(enriched_test["model_name"] == model_name) & (enriched_test["horizon"] == horizon)]
            .sort_values("forecast_origin")
            .reset_index(drop=True)
        )
        residuals = sub["signed_error"].to_numpy(dtype=float)
        n_obs = len(residuals)
        if n_obs <= max_lag:
            raise ValueError(f"Not enough origin observations ({n_obs}) for max_lag={max_lag}")
        acf_vals = acf(residuals, nlags=max_lag, fft=False)
        ci_bound = float(1.96 / np.sqrt(n_obs))
        for lag in range(1, max_lag + 1):
            rows.append(
                {
                    "model_name": model_name,
                    "horizon": int(horizon),
                    "n_origins": int(n_obs),
                    "lag_origin_steps": int(lag),
                    "lag_calendar_days": int(lag * 14),
                    "residual_acf": float(acf_vals[lag]),
                    "bartlett_95ci_bound": ci_bound,
                }
            )
    return pd.DataFrame(rows)


def summarize_importance_by_group(
    ridge_df: pd.DataFrame,
    rf_df: pd.DataFrame,
    xgb_df: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize and compare relative feature-group importance across Ridge, RF, and XGBoost."""
    ridge_norm = ridge_df.copy()
    ridge_norm["ridge_norm"] = ridge_norm["mean_abs_coef"] / ridge_norm["mean_abs_coef"].sum()

    r_g = ridge_norm.groupby("feature_group", as_index=False)["ridge_norm"].sum()
    rf_g = rf_df.groupby("feature_group", as_index=False)["impurity_importance"].sum().rename(
        columns={"impurity_importance": "rf_norm"}
    )
    xgb_g = xgb_df.groupby("feature_group", as_index=False)["mean_importance"].sum().rename(
        columns={"mean_importance": "xgb_norm"}
    )
    merged = r_g.merge(rf_g, on="feature_group").merge(xgb_g, on="feature_group")
    for col in ["ridge_norm", "rf_norm", "xgb_norm"]:
        merged[f"{col}_pct"] = merged[col] * 100.0
    return merged.sort_values("ridge_norm_pct", ascending=False).reset_index(drop=True)


def analyze_q4_extrapolation(
    artifacts: dict[str, Any],
    enriched_test: pd.DataFrame,
    enriched_val: pd.DataFrame,
) -> pd.DataFrame:
    """Compare Validation and Test Q4 target regimes vs purged training target ceiling per model."""
    sup_df = artifacts["supervised_df"]
    target_cols = artifacts["feature_metadata"]["target_columns"]
    origins = pd.to_datetime(sup_df["forecast_origin"])

    rows = []
    for split_name, eval_df, unit_col in [
        ("Validation", enriched_val, "fold"),
        ("Test", enriched_test, "window"),
    ]:
        for unit_id in sorted(eval_df[unit_col].unique()):
            sub_u = eval_df[eval_df[unit_col] == unit_id]
            origin_str = str(sub_u["forecast_origin"].iloc[0])
            mask = get_purged_train_mask(origins, eval_origin=origin_str, horizon=14)
            y_train_flat = sup_df.loc[mask, target_cols].to_numpy(dtype=float).ravel()
            train_max = float(np.max(y_train_flat))
            train_mean = float(np.mean(y_train_flat))
            train_q95 = float(np.quantile(y_train_flat, 0.95))

            for m in ALL_MODELS:
                sm = sub_u[sub_u["model_name"] == m]
                rows.append(
                    {
                        "split": split_name,
                        "unit_id": int(unit_id),
                        "forecast_origin": origin_str,
                        "model_name": m,
                        "train_n_rows": int(mask.sum()),
                        "train_target_mean": train_mean,
                        "train_target_q95": train_q95,
                        "train_target_max": train_max,
                        "actual_mean": float(sm["actual_revenue"].mean()),
                        "actual_max": float(sm["actual_revenue"].max()),
                        "n_days_above_train_q95": int((sm["actual_revenue"] > train_q95).sum()),
                        "n_days_above_train_max": int((sm["actual_revenue"] > train_max).sum()),
                        "pred_mean": float(sm["predicted_revenue"].mean()),
                        "pred_max": float(sm["predicted_revenue"].max()),
                        "max_pred_to_train_max_ratio": float(sm["predicted_revenue"].max() / train_max),
                        "MAE": float(sm["abs_error"].mean()),
                        "ME": float(sm["signed_error"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _moving_block_bootstrap_diff(
    diff: np.ndarray,
    block_len: int = 14,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute moving-block bootstrap 95% CI over sliding 14-day slices of daily error differences."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    n_blocks = int(np.ceil(n / block_len))
    starts = np.arange(0, n - block_len + 1)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        sample = np.concatenate([diff[s : s + block_len] for s in chosen])[:n]
        boot_means[b] = np.mean(sample)
    return float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))


def _window_cluster_bootstrap_diff(
    unit_diff: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute cluster bootstrap 95% CI by resampling intact non-overlapping 14-day forecast windows."""
    rng = np.random.default_rng(seed)
    n_units = len(unit_diff)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_units, size=n_units)
        boot_means[b] = float(np.mean(unit_diff[idx]))
    return float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))


def _holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down multiplicity correction within one hypothesis family."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    adj = np.minimum(1.0, sorted_p * np.arange(m, 0, -1))
    adj = np.maximum.accumulate(adj)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


def compute_baseline_improvement_and_tests(
    enriched_val: pd.DataFrame,
    enriched_test: pd.DataFrame,
) -> pd.DataFrame:
    """Compute improvement percentages vs Naive & Seasonal Naive + paired tests with block bootstrap CIs."""
    rows = []

    for split_name, df, unit_col in [
        ("Validation", enriched_val, "fold"),
        ("Test", enriched_test, "window"),
    ]:
        for baseline in ["Naive Forecast", "Seasonal Naive Forecast"]:
            base_df = df[df["model_name"] == baseline].sort_values(["forecast_origin", "target_date"]).reset_index(drop=True)
            base_mae = float(base_df["abs_error"].mean())
            base_rmse = float(np.sqrt(base_df["squared_error"].mean()))
            base_mape = float(base_df["absolute_percentage_error"].mean())

            for ml_model in ML_MODELS:
                ml_df = df[df["model_name"] == ml_model].sort_values(["forecast_origin", "target_date"]).reset_index(drop=True)
                assert (ml_df["target_date"] == base_df["target_date"]).all()

                ml_mae = float(ml_df["abs_error"].mean())
                ml_rmse = float(np.sqrt(ml_df["squared_error"].mean()))
                ml_mape = float(ml_df["absolute_percentage_error"].mean())

                diff_ae = ml_df["abs_error"].to_numpy(dtype=float) - base_df["abs_error"].to_numpy(dtype=float)
                t_stat, t_p = stats.ttest_rel(ml_df["abs_error"], base_df["abs_error"])
                w_stat, w_p = stats.wilcoxon(diff_ae)
                ci_low, ci_high = _moving_block_bootstrap_diff(diff_ae, block_len=14, n_boot=2000, seed=42)

                ml_unit = ml_df.groupby(unit_col)["abs_error"].mean()
                base_unit = base_df.groupby(unit_col)["abs_error"].mean()
                unit_diff = (ml_unit - base_unit).to_numpy(dtype=float)
                win_count = int((ml_unit < base_unit).sum())
                n_units = int(len(ml_unit))
                win_w_stat, win_w_p = stats.wilcoxon(unit_diff)
                cl_low, cl_high = _window_cluster_bootstrap_diff(unit_diff, n_boot=5000, seed=42)

                rows.append(
                    {
                        "split": split_name,
                        "model_name": ml_model,
                        "baseline_name": baseline,
                        "n_obs": int(len(diff_ae)),
                        "n_units": n_units,
                        "model_MAE": ml_mae,
                        "baseline_MAE": base_mae,
                        "MAE_diff_VND": ml_mae - base_mae,
                        "MAE_improvement_pct": (1.0 - ml_mae / base_mae) * 100.0,
                        "RMSE_improvement_pct": (1.0 - ml_rmse / base_rmse) * 100.0,
                        "MAPE_diff_pp": ml_mape - base_mape,
                        "MAPE_improvement_pct": (1.0 - ml_mape / base_mape) * 100.0,
                        "unit_wins": win_count,
                        "unit_total": n_units,
                        "paired_t_stat": float(t_stat),
                        "paired_t_p_unadjusted": float(t_p),
                        "wilcoxon_stat": float(w_stat),
                        "wilcoxon_p_unadjusted": float(w_p),
                        "block_boot_95ci_low_VND": ci_low,
                        "block_boot_95ci_high_VND": ci_high,
                        "cluster_boot_95ci_low_VND": cl_low,
                        "cluster_boot_95ci_high_VND": cl_high,
                        "unit_wilcoxon_stat": float(win_w_stat),
                        "unit_wilcoxon_p": float(win_w_p),
                    }
                )

    for m1, m2 in [
        ("Ridge Regression", "Random Forest Regressor"),
        ("Ridge Regression", "XGBoost Regressor"),
        ("XGBoost Regressor", "Random Forest Regressor"),
    ]:
        d1 = enriched_test[enriched_test["model_name"] == m1].sort_values(["forecast_origin", "target_date"]).reset_index(drop=True)
        d2 = enriched_test[enriched_test["model_name"] == m2].sort_values(["forecast_origin", "target_date"]).reset_index(drop=True)
        m1_mae = float(d1["abs_error"].mean())
        m2_mae = float(d2["abs_error"].mean())
        diff_ae = d1["abs_error"].to_numpy(dtype=float) - d2["abs_error"].to_numpy(dtype=float)
        t_stat, t_p = stats.ttest_rel(d1["abs_error"], d2["abs_error"])
        w_stat, w_p = stats.wilcoxon(diff_ae)
        ci_low, ci_high = _moving_block_bootstrap_diff(diff_ae, block_len=14, n_boot=2000, seed=42)
        u1 = d1.groupby("window")["abs_error"].mean()
        u2 = d2.groupby("window")["abs_error"].mean()
        u_diff = (u1 - u2).to_numpy(dtype=float)
        n_units = int(len(u1))
        win_w_stat, win_w_p = stats.wilcoxon(u_diff)
        cl_low, cl_high = _window_cluster_bootstrap_diff(u_diff, n_boot=5000, seed=42)
        rows.append(
            {
                "split": "Test_Pairwise_ML",
                "model_name": m1,
                "baseline_name": m2,
                "n_obs": int(len(diff_ae)),
                "n_units": n_units,
                "model_MAE": m1_mae,
                "baseline_MAE": m2_mae,
                "MAE_diff_VND": m1_mae - m2_mae,
                "MAE_improvement_pct": (1.0 - m1_mae / m2_mae) * 100.0,
                "RMSE_improvement_pct": np.nan,
                "MAPE_diff_pp": float(d1["absolute_percentage_error"].mean() - d2["absolute_percentage_error"].mean()),
                "MAPE_improvement_pct": np.nan,
                "unit_wins": int((u1 < u2).sum()),
                "unit_total": n_units,
                "paired_t_stat": float(t_stat),
                "paired_t_p_unadjusted": float(t_p),
                "wilcoxon_stat": float(w_stat),
                "wilcoxon_p_unadjusted": float(w_p),
                "block_boot_95ci_low_VND": ci_low,
                "block_boot_95ci_high_VND": ci_high,
                "cluster_boot_95ci_low_VND": cl_low,
                "cluster_boot_95ci_high_VND": cl_high,
                "unit_wilcoxon_stat": float(win_w_stat),
                "unit_wilcoxon_p": float(win_w_p),
            }
        )

    out_df = pd.DataFrame(rows)
    family_map = {
        "Validation": "Validation_vs_Baselines",
        "Test": "Test_vs_Baselines",
        "Test_Pairwise_ML": "Test_Pairwise_ML",
    }
    out_df["holm_family"] = out_df["split"].map(family_map)
    out_df["unit_wilcoxon_p_holm"] = np.nan
    for fam_name, idx in out_df.groupby("holm_family").groups.items():
        p_raw = out_df.loc[idx, "unit_wilcoxon_p"].to_numpy(dtype=float)
        out_df.loc[idx, "unit_wilcoxon_p_holm"] = _holm_bonferroni(p_raw)
    return out_df


def compute_window_stability_summary(
    val_summary: pd.DataFrame,
    test_summary: pd.DataFrame,
    val_by_fold: pd.DataFrame,
    test_by_window: pd.DataFrame,
) -> pd.DataFrame:
    """Compare Validation vs Test rank, error gap, and fold/window MAE dispersion."""
    val_ranked = val_summary.sort_values("MAE").reset_index(drop=True)
    val_ranked["val_rank"] = np.arange(1, len(val_ranked) + 1)

    test_ranked = test_summary.sort_values("MAE").reset_index(drop=True)
    test_ranked["test_rank"] = np.arange(1, len(test_ranked) + 1)

    rows = []
    for m in ALL_MODELS:
        vr = val_ranked[val_ranked["model_name"] == m].iloc[0]
        tr = test_ranked[test_ranked["model_name"] == m].iloc[0]
        vf = val_by_fold[val_by_fold["model_name"] == m]["MAE"]
        tw = test_by_window[test_by_window["model_name"] == m]["MAE"]
        val_mae = float(vr["MAE"])
        test_mae = float(tr["MAE"])
        rows.append(
            {
                "model_name": m,
                "val_rank": int(vr["val_rank"]),
                "test_rank": int(tr["test_rank"]),
                "rank_shift": int(vr["val_rank"]) - int(tr["test_rank"]),
                "val_MAE": val_mae,
                "test_MAE": test_mae,
                "MAE_gap_VND": test_mae - val_mae,
                "MAE_gap_pct": ((test_mae - val_mae) / val_mae) * 100.0,
                "val_RMSE": float(vr["RMSE"]),
                "test_RMSE": float(tr["RMSE"]),
                "RMSE_gap_pct": ((float(tr["RMSE"]) - float(vr["RMSE"])) / float(vr["RMSE"])) * 100.0,
                "val_MAPE": float(vr["MAPE"]),
                "test_MAPE": float(tr["MAPE"]),
                "val_fold_std_MAE": float(vf.std(ddof=1)),
                "val_fold_min_MAE": float(vf.min()),
                "val_fold_max_MAE": float(vf.max()),
                "test_window_std_MAE": float(tw.std(ddof=1)),
                "test_window_min_MAE": float(tw.min()),
                "test_window_max_MAE": float(tw.max()),
                "test_window_cv_pct": float(tw.std(ddof=1) / tw.mean() * 100.0),
            }
        )
    return pd.DataFrame(rows).sort_values("test_rank").reset_index(drop=True)
