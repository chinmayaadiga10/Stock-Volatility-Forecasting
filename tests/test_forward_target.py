"""Unit tests for forward target calculation (Part 2.A).

Verifies:
1. Synthetic return series manual vs implementation comparison.
2. Target at date t uses strictly returns t+1 through t+5.
3. Terminal 5 observations evaluate to NaN.
"""

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from src.data.process import process_single_stock


class TestForwardTargetCalculation(unittest.TestCase):
    def setUp(self):
        # Create a small synthetic price series: 20 trading days
        np.random.seed(42)
        dates = pd.date_range("2026-01-01", periods=20, freq="B")
        prices = [100.0 * (1.0 + 0.01 * i + 0.005 * ((-1) ** i)) for i in range(20)]
        self.raw_df = pd.DataFrame({
            "Date": dates,
            "Open": prices,
            "High": [p * 1.01 for p in prices],
            "Low": [p * 0.99 for p in prices],
            "Close": prices,
            "Adj Close": prices,
            "Volume": [1000000] * 20,
            "Ticker": "SYNTHETIC"
        })
        self.processed_df, _ = process_single_stock(self.raw_df, "SYNTHETIC")

    def test_manual_forward_rv_and_vol_exact_match(self):
        """Compare manually calculated 5-day forward RV and Vol with process_single_stock."""
        log_ret = np.log(self.raw_df["Adj Close"] / self.raw_df["Adj Close"].shift(1)).values
        sq_ret = log_ret ** 2
        
        N = len(self.raw_df)
        for t in range(N):
            if t + 5 < N:
                # Manual forward 5-day sum: t+1 through t+5
                manual_rv = np.sum(sq_ret[t + 1 : t + 6])
                manual_vol = np.sqrt(manual_rv)
                
                impl_rv = self.processed_df.loc[t, "Target_Forward_RV_5d"]
                impl_vol = self.processed_df.loc[t, "Target_Forward_Volatility_5d"]
                
                self.assertAlmostEqual(
                    manual_rv, impl_rv, places=12,
                    msg=f"Discrepancy in Forward RV at row {t}"
                )
                self.assertAlmostEqual(
                    manual_vol, impl_vol, places=12,
                    msg=f"Discrepancy in Forward Vol at row {t}"
                )

    def test_forward_horizon_indexing_uses_t_plus_1_to_t_plus_5(self):
        """Verify that modifying return at or before t does NOT change target at t, but modifying t+1 DOES."""
        df_mod = self.raw_df.copy()
        # Change price at index 1: affects return at index 1 and return at index 2
        df_mod.loc[1, "Adj Close"] = df_mod.loc[1, "Adj Close"] * 1.10
        proc_mod, _ = process_single_stock(df_mod, "SYNTHETIC")
        
        # Target at t=0 uses returns at 1, 2, 3, 4, 5. So target at t=0 MUST change because r_1 and r_2 changed.
        self.assertNotEqual(
            self.processed_df.loc[0, "Target_Forward_RV_5d"],
            proc_mod.loc[0, "Target_Forward_RV_5d"],
            "Target at t=0 should change when price at t=1 is modified"
        )
        
        # Target at t=2 uses returns at 3, 4, 5, 6, 7. It should NOT be affected by returns at 1 or 2!
        self.assertAlmostEqual(
            self.processed_df.loc[2, "Target_Forward_RV_5d"],
            proc_mod.loc[2, "Target_Forward_RV_5d"],
            places=10,
            msg="Target at t=2 must not depend on return at t=1 or t=2"
        )

    def test_terminal_five_observations_are_nan(self):
        """Verify that the last five observations do not receive invalid targets."""
        N = len(self.processed_df)
        last_5_rv = self.processed_df.loc[N - 5 :, "Target_Forward_RV_5d"]
        last_5_vol = self.processed_df.loc[N - 5 :, "Target_Forward_Volatility_5d"]
        
        self.assertEqual(len(last_5_rv), 5)
        self.assertTrue(last_5_rv.isnull().all(), "Terminal 5 RV values must be NaN")
        self.assertTrue(last_5_vol.isnull().all(), "Terminal 5 Vol values must be NaN")
        
        # Verify row N-6 is NOT NaN
        self.assertFalse(
            np.isnan(self.processed_df.loc[N - 6, "Target_Forward_RV_5d"]),
            "Row N-6 must have a valid target"
        )


if __name__ == "__main__":
    unittest.main()
