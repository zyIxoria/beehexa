"""Leakage, alignment, ordering, and temporal boundary tests for Task 05 Direct Multi-Output."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.build_features import (
    build_direct_supervised_dataset,
    get_purged_train_mask,
)
from src.models.train_models import build_expanding_folds


class TestDirectMultiOutputLeakageAndAlignment(unittest.TestCase):
    """Verify all 12 leakage, alignment, horizon, and purge-boundary guarantees."""

    @classmethod
    def setUpClass(cls) -> None:
        with (PROJECT_ROOT / "config.json").open("r", encoding="utf-8") as fh:
            cls.config = json.load(fh)
        cls.daily_df = pd.read_csv(
            PROJECT_ROOT / cls.config["data_paths"]["processed_dir"] / "daily_delivered_revenue.csv"
        )
        cls.sup_df, cls.meta = build_direct_supervised_dataset(
            cls.daily_df,
            input_date_col="date",
            target_col=cls.config["target_column"],
            horizon=int(cls.config["forecast_horizon"]),
            analysis_start_date=cls.config["analysis_start_date"],
        )
        cls.rev_by_date = cls.daily_df.set_index("date")[cls.config["target_column"]].to_dict()

    def test_lag_1_and_lag_7_exact_origin_alignment(self) -> None:
        """1-2. revenue_lag_1(t) == y(t) and revenue_lag_7(t) == y(t - 6)."""
        for origin_str in ("2021-01-28", "2023-06-15", "2025-12-17"):
            row = self.sup_df.loc[self.sup_df["forecast_origin"] == origin_str].iloc[0]
            t_dt = pd.Timestamp(origin_str)
            d_t = t_dt.strftime("%Y-%m-%d")
            d_t_minus_6 = (t_dt - pd.Timedelta(days=6)).strftime("%Y-%m-%d")

            self.assertEqual(row["revenue_lag_1"], float(self.rev_by_date[d_t]))
            self.assertEqual(row["revenue_lag_7"], float(self.rev_by_date[d_t_minus_6]))

    def test_rolling_mean_7_and_std_14_use_only_history_up_to_t(self) -> None:
        """3-4. Rolling stats at origin t use [t-6..t] and [t-13..t], never t+1."""
        origin_str = "2024-01-03"
        row = self.sup_df.loc[self.sup_df["forecast_origin"] == origin_str].iloc[0]
        t_dt = pd.Timestamp(origin_str)

        w7 = [self.rev_by_date[(t_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d")] for k in range(6, -1, -1)]
        w14 = [self.rev_by_date[(t_dt - pd.Timedelta(days=k)).strftime("%Y-%m-%d")] for k in range(13, -1, -1)]

        self.assertAlmostEqual(row["revenue_roll_mean_7"], float(np.mean(w7)), places=4)
        self.assertAlmostEqual(row["revenue_roll_std_14"], float(np.std(w14, ddof=1)), places=4)

    def test_future_target_perturbation_zero_feature_leakage(self) -> None:
        """5 & 7. Altering ALL revenues after origin t must NOT change features at origin <= t."""
        cutoff_origin = "2024-01-03"
        perturbed = self.daily_df.copy()
        mask_future = pd.to_datetime(perturbed["date"]) > pd.Timestamp(cutoff_origin)
        perturbed.loc[mask_future, self.config["target_column"]] = 999_999_999_999

        sup_pert, _ = build_direct_supervised_dataset(
            perturbed,
            input_date_col="date",
            target_col=self.config["target_column"],
            horizon=int(cls_h := int(self.config["forecast_horizon"])),
            analysis_start_date=self.config["analysis_start_date"],
        )
        fcols = self.meta["feature_columns"]
        before_mask = pd.to_datetime(self.sup_df["forecast_origin"]) <= pd.Timestamp(cutoff_origin)

        pd.testing.assert_frame_equal(
            self.sup_df.loc[before_mask, fcols].reset_index(drop=True),
            sup_pert.loc[before_mask, fcols].reset_index(drop=True),
        )
        # Confirm target_horizon_01 at cutoff_origin DID change (verifying test sensitivity)
        self.assertEqual(
            sup_pert.loc[sup_pert["forecast_origin"] == cutoff_origin, "target_horizon_01"].iloc[0],
            999_999_999_999,
        )
        self.assertEqual(cls_h, 14)

    def test_no_target_or_promo_in_feature_columns(self) -> None:
        """6 & 11. Target columns and is_promo_period must not appear in feature_columns."""
        fset = set(self.meta["feature_columns"])
        tset = set(self.meta["target_columns"])
        self.assertTrue(fset.isdisjoint(tset))
        self.assertNotIn("daily_delivered_revenue", fset)
        self.assertFalse(any("promo" in col.lower() for col in fset))
        self.assertEqual(len(tset), 14)

    def test_all_origins_have_complete_14_targets_and_chronological_order(self) -> None:
        """8 & 9. Every valid origin has 14 future targets, strictly ascending dates, no shuffle."""
        self.assertEqual(self.meta["first_origin"], "2021-01-28")
        self.assertEqual(self.meta["last_origin"], "2025-12-17")
        self.assertEqual(len(self.sup_df), 1785)
        self.assertFalse(self.sup_df.isna().any().any())

        origins_dt = pd.to_datetime(self.sup_df["forecast_origin"])
        self.assertTrue(origins_dt.is_monotonic_increasing)
        self.assertEqual(origins_dt.diff().dropna().dt.days.unique().tolist(), [1])

        # Spot-check target_horizon_01..14 values on first and last origins
        for origin_str in ("2021-01-28", "2025-12-17"):
            row = self.sup_df.loc[self.sup_df["forecast_origin"] == origin_str].iloc[0]
            t_dt = pd.Timestamp(origin_str)
            for h in range(1, 15):
                target_day = (t_dt + pd.Timedelta(days=h)).strftime("%Y-%m-%d")
                self.assertEqual(int(row[f"target_horizon_{h:02d}"]), int(self.rev_by_date[target_day]))

    def test_purged_train_mask_prevents_boundary_target_overlap(self) -> None:
        """10. No training target window [t+1..t+14] may cross into any validation or test origin."""
        val_cfg = self.config["temporal_split"]["validation"]
        val_folds = build_expanding_folds(
            first_origin=val_cfg["first_origin"],
            n_folds=int(val_cfg["n_folds"]),
            horizon=int(val_cfg["horizon"]),
        )
        for fold in val_folds:
            eval_origin = pd.Timestamp(fold["origin"])
            train_mask = get_purged_train_mask(self.sup_df["forecast_origin"], eval_origin, horizon=14)
            eligible_origins = pd.to_datetime(self.sup_df.loc[train_mask, "forecast_origin"])
            max_target_date = eligible_origins.max() + pd.Timedelta(days=14)
            self.assertLessEqual(max_target_date, eval_origin)

        # Specifically check Fold 1: train origins 2021-01-28..2023-12-20 (1057 rows), max target == 2024-01-03
        f1_mask = get_purged_train_mask(self.sup_df["forecast_origin"], val_cfg["first_origin"], horizon=14)
        self.assertEqual(int(f1_mask.sum()), 1057)
        self.assertEqual(self.sup_df.loc[f1_mask, "forecast_origin"].max(), "2023-12-20")

    def test_future_calendar_features_deterministic_only(self) -> None:
        """12. Future horizon calendar features depend only on dates, unaffected by revenue changes."""
        pert = self.daily_df.copy()
        pert[self.config["target_column"]] = 123_456
        sup_const, _ = build_direct_supervised_dataset(
            pert,
            input_date_col="date",
            target_col=self.config["target_column"],
            horizon=14,
            analysis_start_date=self.config["analysis_start_date"],
        )
        cal_cols = (
            self.meta["feature_groups"]["origin_calendar_features"]
            + self.meta["feature_groups"]["future_calendar_features"]
        )
        pd.testing.assert_frame_equal(self.sup_df[cal_cols], sup_const[cal_cols])


if __name__ == "__main__":
    unittest.main()
