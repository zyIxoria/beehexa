"""Unit tests for Task 06 baselines, Direct Multi-Output ML models, leakage-free scaling, and metrics."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import compute_forecast_metrics, compute_mape
from src.features.build_features import build_direct_supervised_dataset, get_purged_train_mask
from src.models.train_models import (
    build_estimator,
    build_expanding_folds,
    evaluate_direct_across_folds,
    predict_direct_baseline,
)


class TestTask06TrainingAndEvaluation(unittest.TestCase):
    """Verify all 13 correctness, leakage, and metric guarantees for Task 06."""

    @classmethod
    def setUpClass(cls) -> None:
        with (PROJECT_ROOT / "config.json").open("r", encoding="utf-8") as fh:
            cls.config = json.load(fh)
        with (PROJECT_ROOT / "data/synthetic/features/feature_metadata.json").open("r", encoding="utf-8") as fh:
            cls.meta = json.load(fh)
        cls.daily_df = pd.read_csv(
            PROJECT_ROOT / cls.config["data_paths"]["processed_dir"] / "daily_delivered_revenue.csv"
        )
        cls.sup_df = pd.read_csv(PROJECT_ROOT / "data/synthetic/features/supervised_features.csv")
        cls.feature_cols = cls.meta["feature_columns"]
        cls.target_cols = cls.meta["target_columns"]

    def test_naive_and_seasonal_naive_14_day_predictions(self) -> None:
        """1-2. Naive repeats y_t; Seasonal Naive repeats exact 7-day cycle [y_{t-6}..y_t]."""
        origin = self.config["temporal_split"]["validation"]["first_origin"]
        hist_df = self.daily_df[self.daily_df["date"] <= origin].sort_values("date")
        last_val = float(hist_df["daily_delivered_revenue"].iloc[-1])
        last_week = hist_df["daily_delivered_revenue"].iloc[-7:].to_numpy(dtype=float)

        naive_pred = predict_direct_baseline(self.daily_df, origin, horizon=14, strategy="naive")
        self.assertEqual(naive_pred.shape, (14,))
        np.testing.assert_allclose(naive_pred, np.full(14, last_val))

        snaive_pred = predict_direct_baseline(self.daily_df, origin, horizon=14, strategy="seasonal_naive")
        self.assertEqual(snaive_pred.shape, (14,))
        np.testing.assert_allclose(snaive_pred, np.concatenate([last_week, last_week]))

    def test_all_ml_models_47_inputs_14_outputs_and_xgb_wrapper(self) -> None:
        """3, 4 & 13. Each ML family consumes 47 features, predicts 14 outputs; XGB uses MultiOutputRegressor."""
        self.assertEqual(len(self.feature_cols), 47)
        self.assertEqual(len(self.target_cols), 14)

        origin = self.config["temporal_split"]["validation"]["first_origin"]
        train_mask = get_purged_train_mask(self.sup_df["forecast_origin"], origin, horizon=14)
        X_tr = self.sup_df.loc[train_mask, self.feature_cols]
        Y_tr = self.sup_df.loc[train_mask, self.target_cols].to_numpy(dtype=float)
        X_te = self.sup_df.loc[self.sup_df["forecast_origin"] == origin, self.feature_cols]

        configs = [
            ("Ridge Regression", {"alpha": 1.0}),
            ("Random Forest Regressor", {"n_estimators": 10, "max_depth": 4, "min_samples_leaf": 2, "random_state": 42}),
            ("XGBoost Regressor", {"n_estimators": 10, "max_depth": 2, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": 42}),
        ]
        for model_name, params in configs:
            est = build_estimator(model_name, params)
            if model_name == "XGBoost Regressor":
                self.assertIsInstance(est, MultiOutputRegressor)
            est.fit(X_tr, Y_tr)
            self.assertEqual(est.n_features_in_, 47)
            pred = est.predict(X_te)
            self.assertEqual(pred.shape, (1, 14))
            self.assertTrue(np.isfinite(pred).all())

    def test_rejects_target_in_features_and_fits_scaler_only_on_train_fold(self) -> None:
        """5 & 6. Rejects target columns in features; StandardScaler fits strictly on training fold."""
        origin = self.config["temporal_split"]["validation"]["first_origin"]
        folds = build_expanding_folds(origin, n_folds=1, horizon=14)
        with self.assertRaises(ValueError):
            evaluate_direct_across_folds(
                self.sup_df,
                self.daily_df,
                feature_columns=self.feature_cols + ["target_horizon_01"],
                target_columns=self.target_cols,
                folds=folds,
                model_name="Ridge Regression",
                params={"alpha": 1.0},
            )

        train_mask = get_purged_train_mask(self.sup_df["forecast_origin"], origin, horizon=14)
        X_train = self.sup_df.loc[train_mask, self.feature_cols]
        Y_train = self.sup_df.loc[train_mask, self.target_cols].to_numpy(dtype=float)

        ridge_pipe = build_estimator("Ridge Regression", {"alpha": 1.0})
        ridge_pipe.fit(X_train, Y_train)
        scaler = ridge_pipe.named_steps["scaler"]

        np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0).to_numpy(dtype=float), rtol=1e-9)
        self.assertFalse(np.allclose(scaler.mean_, self.sup_df[self.feature_cols].mean(axis=0).to_numpy(dtype=float)))

    def test_same_origins_target_dates_and_no_future_leakage_in_inference(self) -> None:
        """7, 8, 9 & 10. All models align on origins/target dates and ignore future revenue perturbations."""
        val_origin = self.config["temporal_split"]["validation"]["first_origin"]
        val_folds = build_expanding_folds(val_origin, n_folds=2, horizon=14)
        _, naive_preds = evaluate_direct_across_folds(
            self.sup_df, self.daily_df, self.feature_cols, self.target_cols, val_folds, "Naive Forecast"
        )
        _, ridge_preds = evaluate_direct_across_folds(
            self.sup_df, self.daily_df, self.feature_cols, self.target_cols, val_folds, "Ridge Regression", {"alpha": 1.0}
        )
        self.assertEqual(naive_preds["forecast_origin"].tolist(), ridge_preds["forecast_origin"].tolist())
        self.assertEqual(naive_preds["target_date"].tolist(), ridge_preds["target_date"].tolist())
        self.assertEqual(naive_preds["target_date"].iloc[0], "2024-01-04")
        self.assertEqual(naive_preds["target_date"].iloc[-1], "2024-01-31")

        # Perturb all revenues AFTER Fold 1 origin -> predictions at Fold 1 MUST be identical
        pert_daily = self.daily_df.copy()
        pert_daily.loc[pd.to_datetime(pert_daily["date"]) > pd.Timestamp(val_origin), "daily_delivered_revenue"] = 888_888_888_888
        pert_sup, _ = build_direct_supervised_dataset(
            pert_daily,
            input_date_col="date",
            target_col="daily_delivered_revenue",
            horizon=14,
            analysis_start_date=self.config["analysis_start_date"],
        )
        f1_only = [val_folds[0]]
        _, ridge_f1_orig = evaluate_direct_across_folds(
            self.sup_df, self.daily_df, self.feature_cols, self.target_cols, f1_only, "Ridge Regression", {"alpha": 1.0}
        )
        _, ridge_f1_pert = evaluate_direct_across_folds(
            pert_sup, pert_daily, self.feature_cols, self.target_cols, f1_only, "Ridge Regression", {"alpha": 1.0}
        )
        np.testing.assert_allclose(
            ridge_f1_orig["predicted_revenue"].to_numpy(),
            ridge_f1_pert["predicted_revenue"].to_numpy(),
            rtol=1e-12,
        )

    def test_metrics_accuracy_and_mape_zero_handling(self) -> None:
        """11 & 12. Verify analytical MAE, RMSE, MAPE and transparent zero-denominator exclusion."""
        y_true = [100.0, 200.0]
        y_pred = [110.0, 180.0]
        m = compute_forecast_metrics(y_true, y_pred)
        # MAE = (10 + 20) / 2 = 15.0; RMSE = sqrt((100 + 400) / 2) = sqrt(250); MAPE = (10% + 10%) / 2 = 10.0%
        self.assertAlmostEqual(float(m["MAE"]), 15.0)
        self.assertAlmostEqual(float(m["RMSE"]), np.sqrt(250.0))
        self.assertAlmostEqual(float(m["MAPE"]), 10.0)
        self.assertEqual(m["mape_excluded_count"], 0)

        # With a zero in y_true: excluded transparently
        mape_z, n_excl = compute_mape([0.0, 100.0, 200.0], [50.0, 110.0, 180.0])
        self.assertEqual(n_excl, 1)
        self.assertAlmostEqual(mape_z, 10.0)

        # All zeros -> NaN with full exclusion count
        mape_all_z, n_excl_all = compute_mape([0.0, 0.0], [10.0, 20.0])
        self.assertEqual(n_excl_all, 2)
        self.assertTrue(np.isnan(mape_all_z))


if __name__ == "__main__":
    unittest.main()
