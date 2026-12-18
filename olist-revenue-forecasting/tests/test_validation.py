"""Unit tests for Task 03 config-driven validation, target rebuilding, and reconciliation."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.validate_synthetic_data import (
    get_target_config,
    rebuild_daily_target,
    reconcile_daily_target,
    validate_business_rules,
    validate_referential_integrity,
    validate_schema,
    validate_temporal_integrity,
)


def _toy_config(start: str = "2023-01-01", end: str = "2023-01-03") -> dict:
    return {
        "target_column": "daily_delivered_revenue",
        "date_column": "order_date",
        "status_column": "order_status",
        "valid_order_status": ["delivered"],
        "currency": "VND",
        "analysis_start_date": start,
        "analysis_end_date": end,
        "target": {
            "column": "daily_delivered_revenue",
            "date_column": "order_date",
            "aggregation": "sum",
            "filters": {
                "order_status_column": "order_status",
                "order_status_value": "delivered",
                "payment_status_column": "payment_status",
                "payment_status_value": "paid",
            },
            "revenue_formula": "quantity * unit_price - discount_amount",
            "include_shipping_fee": False,
            "currency": "VND",
            "retrospective": True,
        },
    }


def _toy_tables() -> dict[str, pd.DataFrame]:
    products = pd.DataFrame(
        {
            "product_id": ["P1", "P2"],
            "category": ["electronics", "fashion"],
            "unit_price": np.array([200_000, 150_000], dtype=np.int64),
            "is_premium": np.array([1, 0], dtype=np.int64),
        }
    )
    orders = pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O3", "O4", "O5"],
            "order_date": ["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03"],
            "order_status": ["delivered", "delivered", "shipped", "canceled", "delivered"],
            "payment_status": ["paid", "pending", "paid", "refunded", "paid"],
            "is_promo_period": np.array([0, 0, 0, 0, 1], dtype=np.int64),
        }
    )
    items = pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4", "O5"],
            "order_item_seq": np.array([1, 2, 1, 1, 1, 1], dtype=np.int64),
            "product_id": ["P1", "P2", "P1", "P1", "P2", "P2"],
            "category": ["electronics", "fashion", "electronics", "electronics", "fashion", "fashion"],
            "quantity": np.array([2, 1, 1, 3, 2, 3], dtype=np.int64),
            "unit_price": np.array([200_000, 150_000, 200_000, 200_000, 150_000, 150_000], dtype=np.int64),
            "discount_amount": np.array([25_000, 15_000, 0, 0, 10_000, 50_000], dtype=np.int64),
        }
    )
    # Valid items:
    # 2023-01-01 (O1 only): (2*200000 - 25000) + (1*150000 - 15000) = 375000 + 135000 = 510000
    # 2023-01-02: 0 (O3 shipped+paid, O4 canceled+refunded)
    # 2023-01-03 (O5 only): 3*150000 - 50000 = 400000
    daily = pd.DataFrame(
        {
            "date": ["2023-01-01", "2023-01-02", "2023-01-03"],
            "daily_delivered_revenue": np.array([510_000, 0, 400_000], dtype=np.int64),
            "daily_order_count": np.array([1, 0, 1], dtype=np.int64),
            "daily_item_count": np.array([3, 0, 3], dtype=np.int64),
        }
    )
    return {
        "synthetic_products.csv": products,
        "synthetic_orders.csv": orders,
        "synthetic_order_items.csv": items,
        "daily_delivered_revenue.csv": daily,
    }


class TestTask03Validation(unittest.TestCase):
    """Controlled fixture tests for Task 03 validation and target rules."""

    def test_rebuild_target_dual_filter_formula_and_grouping(self) -> None:
        """Verify delivered+paid dual filter, exclusions, net revenue formula, and order_date grouping."""
        cfg = _toy_config()
        tbls = _toy_tables()
        rebuilt = rebuild_daily_target(tbls["synthetic_orders.csv"], tbls["synthetic_order_items.csv"], cfg)

        self.assertTrue(np.issubdtype(rebuilt["daily_delivered_revenue"].dtype, np.integer))
        self.assertEqual(rebuilt["date"].tolist(), ["2023-01-01", "2023-01-02", "2023-01-03"])
        # O2 (delivered + pending) excluded on 2023-01-01 -> 510,000
        # O3 (shipped + paid) and O4 (canceled + refunded) excluded on 2023-01-02 -> 0
        # O5 (delivered + paid) included on 2023-01-03 -> 400,000
        self.assertEqual(rebuilt["daily_delivered_revenue"].tolist(), [510_000, 0, 400_000])
        self.assertEqual(rebuilt["daily_order_count"].tolist(), [1, 0, 1])
        self.assertEqual(rebuilt["daily_item_count"].tolist(), [3, 0, 3])

    def test_reconcile_exact_match_and_mismatch_detection(self) -> None:
        """Verify daily reconciliation detects exact match and pinpoints daily discrepancies."""
        cfg = _toy_config()
        tbls = _toy_tables()
        rebuilt = rebuild_daily_target(tbls["synthetic_orders.csv"], tbls["synthetic_order_items.csv"], cfg)

        summary_ok, _ = reconcile_daily_target(tbls["daily_delivered_revenue.csv"], rebuilt, cfg)
        self.assertTrue(summary_ok["exact_match"])
        self.assertEqual(summary_ok["diff_days_count"], 0)
        self.assertEqual(summary_ok["sum_abs_diff_vnd"], 0)
        self.assertIsNone(summary_ok["max_diff_date"])

        corrupted_daily = tbls["daily_delivered_revenue.csv"].copy()
        corrupted_daily.loc[corrupted_daily["date"] == "2023-01-03", "daily_delivered_revenue"] += 15_000
        summary_bad, _ = reconcile_daily_target(corrupted_daily, rebuilt, cfg)
        self.assertFalse(summary_bad["exact_match"])
        self.assertEqual(summary_bad["diff_days_count"], 1)
        self.assertEqual(summary_bad["sum_abs_diff_vnd"], 15_000)
        self.assertEqual(summary_bad["max_abs_diff_vnd"], 15_000)
        self.assertEqual(summary_bad["max_diff_date"], "2023-01-03")

    def test_temporal_integrity_detects_missing_and_duplicate_dates(self) -> None:
        """Verify temporal check passes on clean calendar and catches missing/duplicate dates."""
        cfg = _toy_config()
        tbls = _toy_tables()
        daily = tbls["daily_delivered_revenue.csv"]

        summary_ok, passed_ok = validate_temporal_integrity(daily, cfg)
        self.assertTrue(passed_ok)
        self.assertEqual(summary_ok["missing_dates_count"], 0)
        self.assertEqual(summary_ok["duplicate_dates"], 0)

        missing_df = daily[daily["date"] != "2023-01-02"].copy()
        summary_miss, passed_miss = validate_temporal_integrity(missing_df, cfg)
        self.assertFalse(passed_miss)
        self.assertEqual(summary_miss["missing_dates_count"], 1)
        self.assertEqual(summary_miss["missing_dates_sample"], ["2023-01-02"])

        dup_df = pd.concat([daily, daily.iloc[[1]]], ignore_index=True)
        summary_dup, passed_dup = validate_temporal_integrity(dup_df, cfg)
        self.assertFalse(passed_dup)
        self.assertEqual(summary_dup["duplicate_dates"], 1)

    def test_invalid_schema_business_rules_and_referential_integrity(self) -> None:
        """Verify validators fail cleanly on invalid dtypes, negative values, discounts, and orphans."""
        cfg = _toy_config()
        tbls = _toy_tables()

        _, schema_ok = validate_schema(tbls, cfg)
        _, rules_ok = validate_business_rules(tbls, cfg)
        _, ref_ok = validate_referential_integrity(
            tbls["synthetic_products.csv"],
            tbls["synthetic_orders.csv"],
            tbls["synthetic_order_items.csv"],
            tbls["daily_delivered_revenue.csv"],
        )
        self.assertTrue(schema_ok)
        self.assertTrue(rules_ok)
        self.assertTrue(ref_ok)

        # Invalid float dtype in schema
        bad_schema = copy.deepcopy(tbls)
        bad_schema["daily_delivered_revenue.csv"]["daily_delivered_revenue"] = bad_schema[
            "daily_delivered_revenue.csv"
        ]["daily_delivered_revenue"].astype(float)
        _, schema_bad = validate_schema(bad_schema, cfg)
        self.assertFalse(schema_bad)

        # Business rule violation: discount >= gross & invalid quantity
        bad_rules = copy.deepcopy(tbls)
        bad_rules["synthetic_order_items.csv"].loc[0, "discount_amount"] = 500_000
        bad_rules["synthetic_order_items.csv"].loc[1, "quantity"] = 0
        rules_df, rules_bad = validate_business_rules(bad_rules, cfg)
        self.assertFalse(rules_bad)
        failed_rules = set(rules_df.loc[~rules_df["passed"], "rule"])
        self.assertIn("discount_amount < quantity * unit_price", failed_rules)
        self.assertIn("quantity > 0", failed_rules)

        # Orphan FK violation
        bad_items = tbls["synthetic_order_items.csv"].copy()
        bad_items.loc[0, "order_id"] = "ORPHAN_ORDER"
        ref_df, ref_bad = validate_referential_integrity(
            tbls["synthetic_products.csv"],
            tbls["synthetic_orders.csv"],
            bad_items,
        )
        self.assertFalse(ref_bad)
        self.assertEqual(
            int(ref_df.loc[ref_df["check"] == "FK order_items.order_id -> orders.order_id", "violations"].iloc[0]),
            1,
        )

    def test_validation_does_not_mutate_inputs(self) -> None:
        """All Task 03 validation functions must leave input DataFrames untouched."""
        cfg = _toy_config()
        tbls = _toy_tables()
        originals = {k: v.copy(deep=True) for k, v in tbls.items()}

        validate_schema(tbls, cfg)
        validate_business_rules(tbls, cfg)
        validate_referential_integrity(
            tbls["synthetic_products.csv"],
            tbls["synthetic_orders.csv"],
            tbls["synthetic_order_items.csv"],
            tbls["daily_delivered_revenue.csv"],
        )
        rebuilt = rebuild_daily_target(tbls["synthetic_orders.csv"], tbls["synthetic_order_items.csv"], cfg)
        reconcile_daily_target(tbls["daily_delivered_revenue.csv"], rebuilt, cfg)
        validate_temporal_integrity(tbls["daily_delivered_revenue.csv"], cfg)

        for name, df_before in originals.items():
            pd.testing.assert_frame_equal(tbls[name], df_before, check_dtype=True)

    def test_config_driven_target_definition_and_consistency(self) -> None:
        """Target rebuilding must follow config['target'] filters and reject inconsistent config."""
        cfg = _toy_config()
        tbls = _toy_tables()

        # Verify custom config drives filter & column name dynamically (shipped + paid on O3 = 3*200000=600000)
        custom_cfg = copy.deepcopy(cfg)
        custom_cfg["valid_order_status"] = ["shipped"]
        custom_cfg["target_column"] = "shipped_paid_rev"
        custom_cfg["target"]["column"] = "shipped_paid_rev"
        custom_cfg["target"]["filters"]["order_status_value"] = "shipped"

        rebuilt_custom = rebuild_daily_target(
            tbls["synthetic_orders.csv"],
            tbls["synthetic_order_items.csv"],
            custom_cfg,
        )
        self.assertIn("shipped_paid_rev", rebuilt_custom.columns)
        self.assertEqual(rebuilt_custom["shipped_paid_rev"].tolist(), [0, 600_000, 0])

        # Inconsistent top-level vs nested target config must raise ValueError
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["target"]["currency"] = "USD"
        with self.assertRaises(ValueError):
            get_target_config(bad_cfg)


if __name__ == "__main__":
    unittest.main()
