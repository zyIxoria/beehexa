"""Unit tests, pipeline parity tests, and Streamlit smoke tests for Task 09."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.services.data_service import load_daily_revenue, load_feature_metadata
from app.services.inference_service import (
    EXPORT_COLUMNS,
    ModelArtifactNotFoundError,
    build_export_csv_bytes,
    generate_14_day_forecast,
    load_production_artifacts,
)
from src.models.package_production_models import (
    DEPLOYABLE_MODELS,
    build_inference_features_for_origin,
)
from src.models.train_models import build_estimator

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestTask09ForecastingPipelineAndApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.daily_df = load_daily_revenue()
        cls.feat_meta = load_feature_metadata()
        cls.supervised_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "features" / "supervised_features.csv")
        cls.model_configs = json.loads(
            (PROJECT_ROOT / "results" / "model_evaluation" / "model_configurations.json").read_text(encoding="utf-8")
        )
        cls.artifacts = load_production_artifacts()

    def test_01_load_model_artifacts_and_default_model(self) -> None:
        manifest = self.artifacts["manifest"]
        self.assertEqual(manifest["default_model"], "XGBoost Regressor")
        self.assertEqual(manifest["train_n_samples"], 1785)
        self.assertEqual(manifest["train_origin_end"], "2025-12-17")
        self.assertEqual(set(self.artifacts["estimators"].keys()), set(DEPLOYABLE_MODELS))

    def test_02_03_feature_schema_order_and_pipeline_parity(self) -> None:
        feature_cols = list(self.feat_meta["feature_columns"])
        self.assertEqual(len(feature_cols), 47)
        self.assertNotIn("is_promo_period", feature_cols)
        self.assertEqual(list(self.artifacts["manifest"]["feature_columns"]), feature_cols)

        # Verify exact parity against supervised_features.csv on multiple historical origins
        for test_origin in ("2021-02-15", "2024-06-10", "2025-12-17"):
            inferred_row = build_inference_features_for_origin(
                daily_df=self.daily_df,
                forecast_origin=test_origin,
                feature_columns=feature_cols,
                horizon=14,
                analysis_start_date="2021-01-01",
            )
            self.assertEqual(list(inferred_row.columns), feature_cols)
            expected_row = self.supervised_df[self.supervised_df["forecast_origin"] == test_origin][feature_cols]
            np.testing.assert_allclose(
                inferred_row.to_numpy(dtype=float),
                expected_row.to_numpy(dtype=float),
                rtol=0.0,
                atol=1e-12,
            )

        # Verify serialized artifact predictions at 2025-12-31 match freshly fit pipeline estimators
        X_row = build_inference_features_for_origin(
            daily_df=self.daily_df,
            forecast_origin="2025-12-31",
            feature_columns=feature_cols,
            horizon=14,
            analysis_start_date="2021-01-01",
        )
        X_full = self.supervised_df[feature_cols].to_numpy(dtype=float)
        Y_full = self.supervised_df[list(self.feat_meta["target_columns"])].to_numpy(dtype=float)
        for model_name in DEPLOYABLE_MODELS:
            fresh_est = build_estimator(model_name, dict(self.model_configs[model_name]["params"]))
            fresh_est.fit(X_full, Y_full)
            pred_fresh = np.asarray(fresh_est.predict(X_row.to_numpy(dtype=float)), dtype=float).ravel()
            pred_saved = np.asarray(self.artifacts["estimators"][model_name].predict(X_row.to_numpy(dtype=float)), dtype=float).ravel()
            np.testing.assert_allclose(pred_saved, pred_fresh, rtol=1e-6, atol=1e-2)

    def test_04_missing_values_invalid_inputs_and_leakage_guards(self) -> None:
        feature_cols = list(self.feat_meta["feature_columns"])

        # Missing value in historical target
        bad_nan = self.daily_df.copy()
        bad_nan.loc[bad_nan.index[-1], "daily_delivered_revenue"] = np.nan
        with self.assertRaises(ValueError):
            build_inference_features_for_origin(bad_nan, "2025-12-31", feature_cols)

        # Negative revenue
        bad_neg = self.daily_df.copy()
        bad_neg.loc[bad_neg.index[-5], "daily_delivered_revenue"] = -1000
        with self.assertRaises(ValueError):
            build_inference_features_for_origin(bad_neg, "2025-12-31", feature_cols)

        # Missing calendar date gap
        bad_gap = self.daily_df[self.daily_df["date"] != pd.Timestamp("2025-12-25")].copy()
        with self.assertRaises(ValueError):
            build_inference_features_for_origin(bad_gap, "2025-12-31", feature_cols)

        # Too few days (< 28)
        short_df = self.daily_df.tail(20).copy()
        with self.assertRaises(ValueError):
            build_inference_features_for_origin(short_df, "2025-12-31", feature_cols)

        # Guard against running production artifact in-sample on origin <= train_origin_end
        with self.assertRaises(ValueError):
            generate_14_day_forecast(self.daily_df, "2025-12-17", "XGBoost Regressor", self.artifacts)

        # Strict boundary isolation: perturbing rows AFTER 2025-12-20 must not change features at 2025-12-20
        perturbed = self.daily_df.copy()
        perturbed.loc[perturbed["date"] > pd.Timestamp("2025-12-20"), "daily_delivered_revenue"] = 999_999_999
        f_orig = build_inference_features_for_origin(self.daily_df, "2025-12-20", feature_cols)
        f_pert = build_inference_features_for_origin(perturbed, "2025-12-20", feature_cols)
        np.testing.assert_allclose(f_orig.to_numpy(dtype=float), f_pert.to_numpy(dtype=float), rtol=0, atol=1e-12)

    def test_05_06_07_08_forecast_horizon_dates_finiteness_and_csv_export(self) -> None:
        expected_dates = pd.date_range("2026-01-01", periods=14, freq="D").strftime("%Y-%m-%d").tolist()

        for model_name in DEPLOYABLE_MODELS:
            fdf, summary = generate_14_day_forecast(
                daily_df=self.daily_df,
                forecast_origin="2025-12-31",
                model_name=model_name,
                artifacts=self.artifacts,
            )
            self.assertEqual(len(fdf), 14)
            self.assertEqual(fdf["horizon"].tolist(), list(range(1, 15)))
            self.assertEqual(fdf["forecast_date"].tolist(), expected_dates)
            self.assertTrue((fdf["forecast_origin"] == "2025-12-31").all())
            self.assertTrue(np.isfinite(fdf["predicted_revenue_vnd"].to_numpy(dtype=float)).all())
            self.assertTrue((fdf["predicted_revenue_vnd"] > 0).all())
            self.assertEqual(list(fdf.columns), EXPORT_COLUMNS)
            self.assertNotIn("actual_revenue", fdf.columns)
            self.assertEqual(summary["forecast_start"], "2026-01-01")
            self.assertEqual(summary["forecast_end"], "2026-01-14")

            csv_bytes = build_export_csv_bytes(fdf)
            parsed = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
            self.assertEqual(list(parsed.columns), EXPORT_COLUMNS)
            self.assertEqual(len(parsed), 14)

    def test_09_missing_artifact_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ModelArtifactNotFoundError):
                load_production_artifacts(models_dir=Path(tmpdir))

            # Manifest exists, but joblib missing
            (Path(tmpdir) / "production_manifest.json").write_text(
                json.dumps(self.artifacts["manifest"]), encoding="utf-8"
            )
            with self.assertRaises(ModelArtifactNotFoundError):
                load_production_artifacts(models_dir=Path(tmpdir))

    def test_10_streamlit_app_smoke_all_five_pages(self) -> None:
        app_path = str(PROJECT_ROOT / "app" / "main.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Overview page raised exception: {at.exception}")
        self.assertTrue(len(at.title) >= 1)

        page_labels = [
            "2. Revenue Forecast",
            "3. Model Evaluation",
            "4. Error Analysis",
            "5. About & Methodology",
            "1. Overview Dashboard",
        ]
        for label in page_labels:
            at.sidebar.radio[0].set_value(label).run()
            self.assertEqual(len(at.exception), 0, f"Page '{label}' raised exception: {at.exception}")
            if label == "3. Model Evaluation":
                # Guard against Test/Validation tab mismatch regression
                self.assertEqual(len(at.tabs), 2)
                self.assertIn("Test Holdout", at.tabs[0].label)
                self.assertIn("Validation", at.tabs[1].label)
                tab0_df = at.tabs[0].dataframe[0].value
                tab1_df = at.tabs[1].dataframe[0].value
                self.assertIn("68.33M VND", tab0_df["MAE (M VND)"].tolist())
                self.assertIn("57.13M VND", tab1_df["MAE (M VND)"].tolist())

        # Test clicking forecast button on Page 2
        at.sidebar.radio[0].set_value("2. Revenue Forecast").run()
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(len(at.button) >= 1)
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0, f"Forecast button click raised exception: {at.exception}")
        self.assertTrue(len(at.dataframe) >= 1)


if __name__ == "__main__":
    unittest.main()
