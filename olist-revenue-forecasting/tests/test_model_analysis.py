"""Unit tests for Task 07 error analysis, model interpretation, and leakage isolation (V2)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.error_analysis import (
    ALL_MODELS,
    analyze_q4_extrapolation,
    audit_task06_artifacts,
    compute_baseline_improvement_and_tests,
    compute_error_by_group,
    compute_test_error_summary,
    compute_test_residual_acf,
    compute_window_stability_summary,
    enrich_predictions,
    extract_all_models_permutation_importance,
    extract_rf_feature_importance,
    extract_ridge_coefficients_by_horizon,
    extract_xgb_feature_importance,
    fit_frozen_pretest_estimators,
    get_pre_test_training_slice,
    load_task06_artifacts,
    summarize_importance_by_group,
)
from src.models.train_models import build_expanding_folds

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestTask07ModelAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.artifacts = load_task06_artifacts(PROJECT_ROOT)
        cls.ts = cls.artifacts["config"]["temporal_split"]
        cls.audit = audit_task06_artifacts(cls.artifacts)
        cls.enriched_test = enrich_predictions(cls.artifacts["test_predictions"], cls.artifacts["promo_daily"])
        cls.enriched_val = enrich_predictions(cls.artifacts["val_predictions"], cls.artifacts["promo_daily"])
        cls.test_first_origin = cls.ts["test"]["first_origin"]
        cls.val_first_origin = cls.ts["validation"]["first_origin"]
        val_folds = build_expanding_folds(
            cls.val_first_origin,
            n_folds=int(cls.ts["validation"]["n_folds"]),
            horizon=int(cls.ts["validation"]["horizon"]),
        )
        cls.val_last_origin = val_folds[-1]["origin"]
        cls.fitted, cls.train_df = fit_frozen_pretest_estimators(
            cls.artifacts["supervised_df"],
            cls.artifacts["feature_metadata"],
            cls.artifacts["model_configurations"],
            eval_origin=cls.test_first_origin,
        )

    def test_task06_audit_and_immutability(self) -> None:
        self.assertFalse(self.audit["promo_in_features"])
        self.assertEqual(self.audit["n_features"], 47)
        self.assertEqual(self.audit["n_horizons"], 14)
        for split_name in ("validation", "test"):
            sp = self.audit["splits"][split_name]
            self.assertEqual(sp["n_rows"], 1820)
            self.assertEqual(sp["n_per_model"], 364)
            self.assertEqual(sp["duplicates"], 0)
            self.assertLess(sp["max_mae_diff"], 1e-4)
            self.assertLess(sp["max_rmse_diff"], 1e-4)
            self.assertLess(sp["max_mape_diff"], 1e-4)

    def test_signed_error_convention(self) -> None:
        expected = (
            self.enriched_test["predicted_revenue"].astype(float)
            - self.enriched_test["actual_revenue"].astype(float)
        )
        np.testing.assert_allclose(self.enriched_test["signed_error"], expected, rtol=0, atol=1e-6)
        under = self.enriched_test[self.enriched_test["is_underprediction"] == 1]
        over = self.enriched_test[self.enriched_test["is_overprediction"] == 1]
        self.assertTrue((under["signed_error"] < 0).all())
        self.assertTrue((over["signed_error"] > 0).all())

    def test_recomputed_test_metrics_match_task06(self) -> None:
        summary = compute_test_error_summary(self.enriched_test)
        saved = self.artifacts["test_summary"]
        self.assertEqual(len(summary), 5)
        for _, row in summary.iterrows():
            s = saved[saved["model_name"] == row["model_name"]].iloc[0]
            self.assertAlmostEqual(row["MAE"], float(s["MAE"]), places=2)
            self.assertAlmostEqual(row["RMSE"], float(s["RMSE"]), places=2)
            self.assertAlmostEqual(row["MAPE"], float(s["MAPE"]), places=4)

    def test_weekday_and_promo_grouping(self) -> None:
        wd = compute_error_by_group(self.enriched_test, "weekday")
        self.assertEqual(len(wd), 5 * 7)
        self.assertEqual(set(wd["weekday_idx"].unique()), {0, 1, 2, 3, 4, 5, 6})
        # Check exact weekday assignment on a known 2025 Test promo date: 2025-11-11 is Tuesday (1)
        sample_row = self.enriched_test[self.enriched_test["target_date"] == "2025-11-11"].iloc[0]
        self.assertEqual(int(sample_row["weekday_idx"]), 1)
        self.assertEqual(sample_row["weekday_name"], "Tuesday")
        self.assertEqual(int(sample_row["is_promo_period"]), 1)

        promo = compute_error_by_group(self.enriched_test, "promo_status")
        self.assertEqual(len(promo), 5 * 2)
        xgb_non = promo[(promo["model_name"] == "XGBoost Regressor") & (promo["is_promo_period"] == 0)].iloc[0]
        xgb_pro = promo[(promo["model_name"] == "XGBoost Regressor") & (promo["is_promo_period"] == 1)].iloc[0]
        self.assertEqual(int(xgb_non["n_predictions"]), 333)
        self.assertEqual(int(xgb_pro["n_predictions"]), 31)

    def test_horizon_and_window_coverage(self) -> None:
        by_win = compute_error_by_group(self.enriched_test, "window")
        by_hor = compute_error_by_group(self.enriched_test, "horizon")
        self.assertEqual(len(by_win), 5 * 26)
        self.assertEqual(len(by_hor), 5 * 14)
        self.assertEqual(set(by_hor["model_name"].unique()), set(ALL_MODELS))
        self.assertEqual(set(by_hor["horizon"].unique()), set(range(1, 15)))

    def test_pretest_fitting_has_zero_test_leakage(self) -> None:
        _, _, train_df = get_pre_test_training_slice(
            self.artifacts["supervised_df"],
            self.artifacts["feature_metadata"],
            eval_origin=self.test_first_origin,
            horizon=14,
        )
        max_origin = pd.to_datetime(train_df["forecast_origin"]).max()
        max_target_date = max_origin + pd.Timedelta(days=14)
        min_test_target = pd.to_datetime(self.enriched_test["target_date"]).min()
        self.assertLessEqual(max_origin, pd.Timestamp(self.test_first_origin) - pd.Timedelta(days=14))
        self.assertLess(max_target_date, min_test_target)

    def test_feature_importance_extraction_shapes_and_normalization(self) -> None:
        ridge_df = extract_ridge_coefficients_by_horizon(
            self.fitted["Ridge Regression"],
            self.artifacts["feature_metadata"],
        )
        rf_df = extract_rf_feature_importance(
            self.fitted["Random Forest Regressor"],
            self.artifacts["feature_metadata"],
            supervised_df=self.artifacts["supervised_df"],
            model_configs=self.artifacts["model_configurations"],
            val_first_origin=self.val_first_origin,
            val_last_origin=self.val_last_origin,
        )
        xgb_df = extract_xgb_feature_importance(
            self.fitted["XGBoost Regressor"],
            self.artifacts["feature_metadata"],
        )
        self.assertEqual(len(ridge_df), 47)
        self.assertEqual(len(rf_df), 47)
        self.assertEqual(len(xgb_df), 47)
        self.assertAlmostEqual(float(rf_df["impurity_importance"].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(xgb_df["mean_importance"].sum()), 1.0, places=5)
        self.assertFalse(rf_df["val_perm_importance_mae"].isna().any())

        grp = summarize_importance_by_group(ridge_df, rf_df, xgb_df)
        self.assertAlmostEqual(float(grp["ridge_norm_pct"].sum()), 100.0, places=4)
        self.assertAlmostEqual(float(grp["rf_norm_pct"].sum()), 100.0, places=4)
        self.assertAlmostEqual(float(grp["xgb_norm_pct"].sum()), 100.0, places=4)

    def test_extrapolation_and_statistical_summaries(self) -> None:
        extrap = analyze_q4_extrapolation(self.artifacts, self.enriched_test, self.enriched_val)
        self.assertEqual(len(extrap), (26 + 26) * 5)
        imp = compute_baseline_improvement_and_tests(self.enriched_val, self.enriched_test)
        self.assertEqual(len(imp), 15)  # 6 val + 6 test + 3 pairwise ML
        self.assertIn("cluster_boot_95ci_low_VND", imp.columns)
        self.assertIn("cluster_boot_95ci_high_VND", imp.columns)
        self.assertIn("holm_family", imp.columns)
        self.assertIn("unit_wilcoxon_p_holm", imp.columns)
        self.assertFalse(imp["cluster_boot_95ci_low_VND"].isna().any())
        self.assertFalse(imp["unit_wilcoxon_p_holm"].isna().any())
        self.assertTrue((imp["unit_wilcoxon_p_holm"] >= imp["unit_wilcoxon_p"] - 1e-12).all())
        self.assertTrue((imp["unit_wilcoxon_p_holm"] <= 1.0 + 1e-12).all())
        stab = compute_window_stability_summary(
            self.artifacts["val_summary"],
            self.artifacts["test_summary"],
            self.artifacts["val_by_fold"],
            self.artifacts["test_by_window"],
        )
        self.assertEqual(len(stab), 5)
        xgb_row = stab[stab["model_name"] == "XGBoost Regressor"].iloc[0]
        self.assertEqual(int(xgb_row["val_rank"]), 1)
        self.assertEqual(int(xgb_row["test_rank"]), 1)

    def test_unified_permutation_importance_three_models_and_residual_acf(self) -> None:
        perm_df = extract_all_models_permutation_importance(
            self.artifacts["supervised_df"],
            self.artifacts["feature_metadata"],
            self.artifacts["model_configurations"],
            val_first_origin=self.val_first_origin,
            val_last_origin=self.val_last_origin,
            n_repeats=15,
            random_state=42,
        )
        expected_cols = {
            "model",
            "feature",
            "baseline_mae_VND",
            "permuted_mae_mean_VND",
            "val_perm_importance_mae",
            "val_perm_importance_std",
            "n_repeats",
        }
        self.assertTrue(expected_cols.issubset(set(perm_df.columns)))
        self.assertEqual(len(perm_df), 3 * 47)
        self.assertEqual(
            set(perm_df["model"].unique()),
            {"Ridge Regression", "Random Forest Regressor", "XGBoost Regressor"},
        )
        self.assertTrue((perm_df["n_repeats"] == 15).all())
        self.assertFalse(perm_df[list(expected_cols)].isna().any().any())
        np.testing.assert_allclose(
            perm_df["permuted_mae_mean_VND"],
            perm_df["baseline_mae_VND"] + perm_df["val_perm_importance_mae"],
            rtol=0,
            atol=1e-4,
        )

        # Verify RF unified permutation matches existing RF helper identically
        rf_single = extract_rf_feature_importance(
            self.fitted["Random Forest Regressor"],
            self.artifacts["feature_metadata"],
            supervised_df=self.artifacts["supervised_df"],
            model_configs=self.artifacts["model_configurations"],
            val_first_origin=self.val_first_origin,
            val_last_origin=self.val_last_origin,
        )[["feature", "val_perm_importance_mae"]].rename(columns={"val_perm_importance_mae": "single_mae"})
        rf_uni = perm_df[perm_df["model"] == "Random Forest Regressor"][["feature", "val_perm_importance_mae"]]
        merged_rf = rf_single.merge(rf_uni, on="feature")
        np.testing.assert_allclose(merged_rf["single_mae"], merged_rf["val_perm_importance_mae"], rtol=0, atol=1e-6)

        acf_df = compute_test_residual_acf(self.enriched_test, models=("XGBoost Regressor", "Ridge Regression"), horizon=1, max_lag=8)
        self.assertEqual(len(acf_df), 2 * 8)
        self.assertTrue((acf_df["n_origins"] == 26).all())
        self.assertTrue((acf_df["lag_calendar_days"] == acf_df["lag_origin_steps"] * 14).all())
        self.assertTrue((acf_df["residual_acf"].abs() <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
