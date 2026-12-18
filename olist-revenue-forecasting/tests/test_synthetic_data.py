"""Unit tests for Synthetic-only dataset, feature engineering, recursive forecasting, and folds."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.generate_synthetic_data import (
    aggregate_daily_delivered_revenue,
    generate_all_synthetic_data,
    validate_synthetic_dataset,
)
from src.evaluation.metrics import compute_all_metrics
from src.features.build_features import build_supervised_dataset
from src.forecasting.recursive import (
    build_single_step_features,
    recursive_forecast_baseline,
    recursive_forecast_model,
)
from src.models.train_models import build_expanding_folds


class _DummyOffsetModel:
    """Deterministic stub model returning revenue_lag_1 + 1000 for testing."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["revenue_lag_1"].to_numpy(dtype=float) + 1000.0


class TestSyntheticDataGeneration(unittest.TestCase):
    """Verify deterministic generation, integrity, integer VND, and target consistency."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = PROJECT_ROOT / "config.json"
        with cls.config_path.open("r", encoding="utf-8") as fh:
            cls.config = json.load(fh)
        cls.run_a = generate_all_synthetic_data(config_path=cls.config_path, write_files=False)

    def test_random_seed_reproducibility(self) -> None:
        """Two independent runs with the same seed must produce identical DataFrames."""
        run_b = generate_all_synthetic_data(config_path=self.config_path, write_files=False)
        for key in ("products", "orders", "order_items", "daily_revenue"):
            pd.testing.assert_frame_equal(self.run_a[key], run_b[key], check_dtype=True)

    def test_different_seed_changes_output(self) -> None:
        """Changing the random seed must generate different realizations."""
        run_other = generate_all_synthetic_data(
            config_path=self.config_path,
            seed_override=99,
            write_files=False,
        )
        self.assertFalse(self.run_a["daily_revenue"].equals(run_other["daily_revenue"]))

    def test_schema_and_integer_vnd_constraints(self) -> None:
        """Verify integer VND dtypes, positive prices, and strict discount bounds."""
        products = self.run_a["products"]
        items = self.run_a["order_items"]
        daily = self.run_a["daily_revenue"]

        self.assertEqual(len(products), 120)
        self.assertEqual(products["category"].nunique(), 6)
        self.assertTrue(np.issubdtype(products["unit_price"].dtype, np.integer))
        self.assertTrue(np.issubdtype(items["unit_price"].dtype, np.integer))
        self.assertTrue(np.issubdtype(items["discount_amount"].dtype, np.integer))
        self.assertTrue(np.issubdtype(daily["daily_delivered_revenue"].dtype, np.integer))

        line_gross = items["quantity"] * items["unit_price"]
        self.assertTrue((items["discount_amount"] >= 0).all())
        self.assertTrue((items["discount_amount"] < line_gross).all())

    def test_key_integrity_and_revenue_reconciliation(self) -> None:
        """Verify PK/FK integrity, 1826-day calendar, and exact delivered+paid target match."""
        products = self.run_a["products"]
        orders = self.run_a["orders"]
        items = self.run_a["order_items"]
        daily = self.run_a["daily_revenue"]

        self.assertEqual(len(daily), 1826)
        self.assertEqual(daily["date"].iloc[0], self.config["analysis_start_date"])
        self.assertEqual(daily["date"].iloc[-1], self.config["analysis_end_date"])

        valid_order_ids = orders.loc[
            (orders["order_status"] == "delivered") & (orders["payment_status"] == "paid"),
            "order_id",
        ]
        delivered_items = items[items["order_id"].isin(valid_order_ids)].copy()
        delivered_items["net_rev"] = (
            delivered_items["quantity"] * delivered_items["unit_price"]
            - delivered_items["discount_amount"]
        )
        merged_daily = (
            delivered_items.merge(orders[["order_id", "order_date"]], on="order_id", how="inner")
            .groupby("order_date")["net_rev"]
            .sum()
            .sort_index()
        )
        expected_series = pd.Series(
            daily["daily_delivered_revenue"].to_numpy(),
            index=daily["date"].to_numpy(),
            name="net_rev",
        )
        pd.testing.assert_series_equal(merged_daily, expected_series, check_names=False)

        summary = validate_synthetic_dataset(
            products_df=products,
            orders_df=orders,
            order_items_df=items,
            daily_df=daily,
            start_date=self.config["analysis_start_date"],
            end_date=self.config["analysis_end_date"],
        )
        self.assertEqual(summary["zero_revenue_days"], 0)

    def test_target_requires_both_delivered_and_paid(self) -> None:
        """Orders missing either delivered status or paid status must be excluded."""
        toy_orders = pd.DataFrame(
            {
                "order_id": ["O1", "O2", "O3"],
                "order_date": ["2025-01-01", "2025-01-01", "2025-01-02"],
                "order_status": ["delivered", "delivered", "shipped"],
                "payment_status": ["paid", "pending", "paid"],
                "is_promo_period": [0, 0, 0],
            }
        )
        toy_items = pd.DataFrame(
            {
                "order_id": ["O1", "O2", "O3"],
                "order_item_seq": [1, 1, 1],
                "product_id": ["P1", "P1", "P1"],
                "category": ["electronics"] * 3,
                "quantity": [2, 1, 1],
                "unit_price": [100_000, 200_000, 300_000],
                "discount_amount": [10_000, 0, 0],
            }
        )
        daily = aggregate_daily_delivered_revenue(
            orders_df=toy_orders,
            order_items_df=toy_items,
            start_date="2025-01-01",
            end_date="2025-01-02",
        )
        self.assertEqual(daily.loc[daily["date"] == "2025-01-01", "daily_delivered_revenue"].iloc[0], 190_000)
        self.assertEqual(daily.loc[daily["date"] == "2025-01-02", "daily_delivered_revenue"].iloc[0], 0)

    def test_disk_export_roundtrip_excludes_transactions_view(self) -> None:
        """Verify CSV export writes core tables and does NOT write synthetic_transactions.csv."""
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir) / "raw"
            proc_dir = Path(tmpdir) / "processed"
            generate_all_synthetic_data(
                config_path=self.config_path,
                output_raw_dir=raw_dir,
                output_processed_dir=proc_dir,
                write_files=True,
            )
            for fname in (
                "synthetic_products.csv",
                "synthetic_orders.csv",
                "synthetic_order_items.csv",
            ):
                self.assertTrue((raw_dir / fname).exists())
            self.assertFalse((raw_dir / "synthetic_transactions.csv").exists())
            self.assertTrue((proc_dir / "daily_delivered_revenue.csv").exists())


class TestDynamicExpandingFolds(unittest.TestCase):
    """Verify dynamic expanding-window fold generation for Synthetic splits."""

    def test_synthetic_validation_and_test_folds(self) -> None:
        val_folds = build_expanding_folds(first_origin="2024-01-03", n_folds=26, horizon=14)
        self.assertEqual(len(val_folds), 26)
        self.assertEqual(val_folds[0], {"fold": 1, "origin": "2024-01-03", "val_start": "2024-01-04", "val_end": "2024-01-17"})
        self.assertEqual(val_folds[-1], {"fold": 26, "origin": "2024-12-18", "val_start": "2024-12-19", "val_end": "2025-01-01"})

        test_folds = build_expanding_folds(first_origin="2025-01-01", n_folds=26, horizon=14)
        self.assertEqual(len(test_folds), 26)
        self.assertEqual(test_folds[0]["val_start"], "2025-01-02")
        self.assertEqual(test_folds[-1]["val_end"], "2025-12-31")

    def test_invalid_fold_arguments(self) -> None:
        with self.assertRaises(ValueError):
            build_expanding_folds("2024-01-03", n_folds=0, horizon=14)
        with self.assertRaises(ValueError):
            build_expanding_folds("2024-01-03", n_folds=26, horizon=0)


class TestFeatureEngineeringAndRecursiveForecasting(unittest.TestCase):
    """Verify leakage-free feature construction, recursive inference, and metrics."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.daily_path = PROJECT_ROOT / "data" / "synthetic" / "processed" / "daily_delivered_revenue.csv"
        cls.daily_df = pd.read_csv(cls.daily_path)

    def test_build_supervised_dataset_synthetic_shape_and_no_leakage(self) -> None:
        sup_df, groups = build_supervised_dataset(
            self.daily_df,
            input_date_col="date",
            output_date_col="order_date",
            target_col="daily_delivered_revenue",
        )
        # 1826 days - 28 warmup days = 1798 rows; 1 date + 30 features + 1 target = 32 cols
        self.assertEqual(len(sup_df), 1798)
        self.assertEqual(sup_df.shape[1], 32)
        self.assertEqual(sup_df["order_date"].iloc[0], "2021-01-29")
        self.assertEqual(sup_df["order_date"].iloc[-1], "2025-12-31")
        self.assertFalse(sup_df.isna().any().any())

        feature_cols = (
            groups["lag_features"]
            + groups["rolling_features"]
            + groups["calendar_features"]
            + groups["time_index"]
        )
        self.assertEqual(len(feature_cols), 30)

        # Future perturbation check: altering target at 2024-05-01 must NOT change features before it
        perturbed = self.daily_df.copy()
        perturbed.loc[perturbed["date"] == "2024-05-01", "daily_delivered_revenue"] = 999_999_999_999
        sup_pert, _ = build_supervised_dataset(perturbed, output_date_col="order_date")

        before_mask = sup_df["order_date"] <= "2024-05-01"
        pd.testing.assert_frame_equal(
            sup_df.loc[before_mask, feature_cols].reset_index(drop=True),
            sup_pert.loc[before_mask, feature_cols].reset_index(drop=True),
        )
        # Target at 2024-05-01 must appear in revenue_lag_1 on 2024-05-02
        next_day_lag1 = sup_pert.loc[sup_pert["order_date"] == "2024-05-02", "revenue_lag_1"].iloc[0]
        self.assertEqual(next_day_lag1, 999_999_999_999.0)

    def test_single_step_matches_batch_and_recursive_14_days(self) -> None:
        sup_df, groups = build_supervised_dataset(self.daily_df, output_date_col="order_date")
        feature_cols = (
            groups["lag_features"]
            + groups["rolling_features"]
            + groups["calendar_features"]
            + groups["time_index"]
        )
        origin = "2025-01-01"
        target_date = "2025-01-02"
        hist_df = self.daily_df[self.daily_df["date"] <= origin].sort_values("date")

        single_row = build_single_step_features(
            history_values=hist_df["daily_delivered_revenue"].to_numpy(dtype=float),
            forecast_date=target_date,
            analysis_start_date="2021-01-01",
            feature_columns=feature_cols,
        )
        expected_row = sup_df.loc[sup_df["order_date"] == target_date, feature_cols].reset_index(drop=True)
        np.testing.assert_allclose(single_row.to_numpy(dtype=float), expected_row.to_numpy(dtype=float), rtol=1e-9, atol=1e-6)

        forecast_dates = pd.date_range("2025-01-02", periods=14, freq="D").strftime("%Y-%m-%d").tolist()
        preds = recursive_forecast_model(
            model=_DummyOffsetModel(),
            history_dates=hist_df["date"].tolist(),
            history_values=hist_df["daily_delivered_revenue"].to_numpy(dtype=float),
            forecast_dates=forecast_dates,
            analysis_start_date="2021-01-01",
            feature_columns=feature_cols,
        )
        last_val = float(hist_df["daily_delivered_revenue"].iloc[-1])
        expected_preds = np.array([last_val + 1000.0 * (i + 1) for i in range(14)])
        np.testing.assert_allclose(preds, expected_preds)

    def test_baselines_and_metrics(self) -> None:
        hist = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0]
        naive_preds = recursive_forecast_baseline(hist, horizon=14, strategy="naive")
        self.assertTrue(np.all(naive_preds == 700.0))

        snaive_preds = recursive_forecast_baseline(hist, horizon=14, strategy="seasonal_naive")
        np.testing.assert_allclose(snaive_preds, np.array(hist + hist))

        metrics = compute_all_metrics([100.0, 200.0], [110.0, 180.0])
        self.assertAlmostEqual(metrics["MAE"], 15.0)
        self.assertAlmostEqual(metrics["RMSE"], np.sqrt((100.0 + 400.0) / 2.0))
        self.assertGreater(metrics["sMAPE"], 0.0)


if __name__ == "__main__":
    unittest.main()
