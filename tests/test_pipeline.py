"""Verification tests for the processed F1 modeling dataset and schema.

Run via:
    python -m unittest tests/test_pipeline.py -v
"""

from __future__ import annotations

import unittest

import pandas as pd

from src.data import FORBIDDEN_INRACE_COLUMNS, load_raw_tables
from src.features import (
    ALL_FEATURES,
    FEATURE_GROUPS,
    TEST_START_YEAR,
    TRAIN_END_YEAR,
    build_modeling_dataset,
    run_adversarial_leakage_audit,
)
from src.utils import DATA_PROCESSED_DIR


class TestF1PipelineIntegrity(unittest.TestCase):
    """Data-hygiene, schema, and adversarial leakage-invariance tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.csv_path = DATA_PROCESSED_DIR / "f1_modeling_2010_2024.csv"
        cls.mod_df = pd.read_csv(cls.csv_path)
        cls.raw_tables = load_raw_tables()
        cls.rebuilt_df = build_modeling_dataset(cls.raw_tables)
        cls.leakage_audit = run_adversarial_leakage_audit(cls.raw_tables, orig_df=cls.rebuilt_df)

    def test_processed_csv_exists(self) -> None:
        self.assertTrue(self.csv_path.exists())
        self.assertEqual(len(self.mod_df), len(self.rebuilt_df))
        for col in ALL_FEATURES:
            a = self.mod_df[col].to_numpy(dtype=float)
            b = self.rebuilt_df[col].to_numpy(dtype=float)
            self.assertTrue((pd.isna(a) == pd.isna(b)).all(), f"NaN mismatch in {col}")
            mask = ~pd.isna(a)
            if mask.any():
                self.assertLess(float(abs(a[mask] - b[mask]).max()), 1e-12, f"Value drift in {col}")

    def test_period_and_target_balance(self) -> None:
        self.assertEqual(int(self.mod_df["year"].min()), 2010)
        self.assertEqual(int(self.mod_df["year"].max()), 2024)
        pos_rate = float(self.mod_df["top10"].mean())
        self.assertGreater(pos_rate, 0.45)
        self.assertLess(pos_rate, 0.50)

    def test_pit_lane_scrubbing(self) -> None:
        pit_rows = self.mod_df[self.mod_df["is_pit_lane_start"] == 1]
        self.assertGreater(len(pit_rows), 50)
        self.assertTrue((pit_rows["grid_clean"] > pit_rows["n_entries"]).all())
        self.assertTrue((self.mod_df["grid_clean"] >= 1.0).all())

    def test_feature_groups_disjoint_and_no_inrace_columns(self) -> None:
        seen: set[str] = set()
        for grp_name, cols in FEATURE_GROUPS.items():
            for col in cols:
                self.assertNotIn(col, seen, f"Duplicate feature {col} in {grp_name}")
                self.assertNotIn(col, FORBIDDEN_INRACE_COLUMNS, f"Forbidden column {col}")
                seen.add(col)
        self.assertEqual(seen, set(ALL_FEATURES))

    def test_strict_temporal_split_boundaries(self) -> None:
        dev_df = self.mod_df[self.mod_df["split"] == "train_dev"]
        test_df = self.mod_df[self.mod_df["split"] == "test"]
        self.assertLess(int(dev_df["year"].max()), int(test_df["year"].min()))
        self.assertEqual(int(dev_df["year"].max()), TRAIN_END_YEAR)
        self.assertEqual(int(test_df["year"].min()), TEST_START_YEAR)

    def test_adversarial_future_mutation_invariance(self) -> None:
        """Mutating future races (2022-2024 and late 2023-2024) leaves all earlier features identical."""
        self.assertEqual(self.leakage_audit["future_mutation_max_abs_diff"], 0.0)

    def test_adversarial_same_race_mutation_invariance(self) -> None:
        """Mutating same-race post-qualifying results (both cars/team) leaves race-t features identical."""
        self.assertEqual(self.leakage_audit["same_race_mutation_max_abs_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
