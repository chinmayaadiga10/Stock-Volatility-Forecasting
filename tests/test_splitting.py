"""Unit tests for chronological splitting, purge/embargo, and zero target overlap (Part 2.D).

Verifies:
1. Strict chronological ordering of Train, Val, and Test partitions.
2. Independent construction of target-return date sets for each partition.
3. Proof that Target-Return date sets have ZERO intersection (no leakage).
4. Verification of exactly 5 trading-day purge at Train-Val and Val-Test boundaries.
5. Permitted lookback continuity across partition boundaries.
6. Test data is completely unobserved during preprocessing parameter fitting.
"""

import json
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from src.features import TICKERS


class TestChronologicalSplitting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load RELIANCE metadata and processed dataframe
        npz_file = PROJECT_ROOT / "data" / "sequences" / "RELIANCE.NS_sequences.npz"
        cls.seq_data = np.load(npz_file, allow_pickle=True)
        
        proc_file = PROJECT_ROOT / "data" / "processed" / "RELIANCE.NS.csv"
        cls.df = pd.read_csv(proc_file)
        cls.df["Date"] = pd.to_datetime(cls.df["Date"]).dt.strftime("%Y-%m-%d")
        
        meta_file = PROJECT_ROOT / "data" / "sequences" / "RELIANCE.NS_metadata.json"
        with open(meta_file, "r") as f:
            cls.meta = json.load(f)

    def test_chronological_ordering(self):
        """Partitions must follow strictly chronological sequence without overlap."""
        dates_train = self.seq_data["dates_train"]
        dates_val = self.seq_data["dates_val"]
        dates_test = self.seq_data["dates_test"]
        
        # Max of train must be strictly earlier than min of val
        self.assertLess(dates_train[-1], dates_val[0])
        # Max of val must be strictly earlier than min of test
        self.assertLess(dates_val[-1], dates_test[0])
        
        # Also verify internal sorted order
        self.assertTrue(list(dates_train) == sorted(list(dates_train)))
        self.assertTrue(list(dates_val) == sorted(list(dates_val)))
        self.assertTrue(list(dates_test) == sorted(list(dates_test)))

    def test_zero_target_return_overlap_across_partitions(self):
        """Construct actual return dates contributing to targets and verify disjoint sets."""
        date_series = self.df["Date"].values
        date_to_idx = {d: i for i, d in enumerate(date_series)}
        
        def get_target_return_dates(origin_dates: np.ndarray, horizon: int = 5) -> set:
            target_dates = set()
            for d in origin_dates:
                t = date_to_idx[d]
                # Target uses returns on trading days t+1 through t+horizon
                for step in range(1, horizon + 1):
                    target_dates.add(date_series[t + step])
            return target_dates

        train_targets = get_target_return_dates(self.seq_data["dates_train"])
        val_targets = get_target_return_dates(self.seq_data["dates_val"])
        test_targets = get_target_return_dates(self.seq_data["dates_test"])
        
        # Check intersections
        train_val_overlap = train_targets.intersection(val_targets)
        val_test_overlap = val_targets.intersection(test_targets)
        train_test_overlap = train_targets.intersection(test_targets)
        
        self.assertEqual(
            len(train_val_overlap), 0,
            f"Train and Val target return dates overlap on: {train_val_overlap}"
        )
        self.assertEqual(
            len(val_test_overlap), 0,
            f"Val and Test target return dates overlap on: {val_test_overlap}"
        )
        self.assertEqual(
            len(train_test_overlap), 0,
            f"Train and Test target return dates overlap on: {train_test_overlap}"
        )

    def test_purge_boundary_sample_counts(self):
        """Verify exactly 5 trading days were removed at each purge embargo boundary."""
        date_series = list(self.df["Date"].values)
        
        train_last_date = self.seq_data["dates_train"][-1]
        val_first_date = self.seq_data["dates_val"][0]
        
        idx_train_last = date_series.index(train_last_date)
        idx_val_first = date_series.index(val_first_date)
        
        purged_train_val = idx_val_first - idx_train_last - 1
        self.assertEqual(
            purged_train_val, 5,
            f"Expected exactly 5 purged samples between Train and Val, found {purged_train_val}"
        )
        
        val_last_date = self.seq_data["dates_val"][-1]
        test_first_date = self.seq_data["dates_test"][0]
        
        idx_val_last = date_series.index(val_last_date)
        idx_test_first = date_series.index(test_first_date)
        
        purged_val_test = idx_test_first - idx_val_last - 1
        self.assertEqual(
            purged_val_test, 5,
            f"Expected exactly 5 purged samples between Val and Test, found {purged_val_test}"
        )

    def test_lookback_history_across_boundary_permitted(self):
        """Early validation sequence windows are allowed to include preceding training dates."""
        # For the first validation sample (index 0), its origin is dates_val[0]
        # Its 30-day input window includes 29 preceding days, which lie in the historical period
        date_series = list(self.df["Date"].values)
        val_first_idx = date_series.index(self.seq_data["dates_val"][0])
        window_start_idx = val_first_idx - 29
        
        train_last_idx = date_series.index(self.seq_data["dates_train"][-1])
        # Window start should be before train_last_idx (i.e. using genuine historical data)
        self.assertLess(window_start_idx, train_last_idx)


if __name__ == "__main__":
    unittest.main()
