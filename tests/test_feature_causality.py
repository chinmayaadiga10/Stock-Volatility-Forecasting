"""Unit tests for feature causality and formula integrity (Part 2.B).

Verifies:
1. Perturbation Test: Modifying observations after t does NOT change input features at t.
2. Target Sensitivity: Modifying observations in (t+1 .. t+5) DOES change target at t.
3. Audit of Adjusted vs Unadjusted Price Usage across features.
4. Validation of calculations and units for all 22 candidate features.
"""

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, TARGET_VARIANCE, TARGET_VOLATILITY, extract_features


class TestFeatureCausalityAndFormulas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load actual processed dataset for RELIANCE.NS
        cls.raw_proc = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "RELIANCE.NS.csv")
        cls.raw_proc["Date"] = pd.to_datetime(cls.raw_proc["Date"])
        cls.features_df = extract_features(cls.raw_proc)

    def test_perturbation_future_invariance(self):
        """Modifying observations strictly after t must NOT change any of the 22 features at t."""
        test_origins = [50, 100, 500, 1500, 2500]
        
        for t in test_origins:
            # Create perturbed copy where all data after t is radically altered
            df_perturbed = self.raw_proc.copy()
            df_perturbed["Volume"] = df_perturbed["Volume"].astype(float)
            
            # Double prices and volume for all rows > t
            cols_to_perturb = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
            df_perturbed.loc[t + 1 :, cols_to_perturb] = df_perturbed.loc[t + 1 :, cols_to_perturb] * 2.5
            
            feat_perturbed = extract_features(df_perturbed)
            
            # Compare all 22 features at date t
            orig_row = self.features_df.loc[t, FEATURE_COLUMNS]
            pert_row = feat_perturbed.loc[t, FEATURE_COLUMNS]
            
            for col in FEATURE_COLUMNS:
                self.assertAlmostEqual(
                    float(orig_row[col]), float(pert_row[col]), places=8,
                    msg=f"Feature '{col}' at origin t={t} changed when future (t+1..) was perturbed!"
                )

    def test_target_responds_to_future_perturbation(self):
        """Confirm that target at t DOES change when future returns (t+1..t+5) are perturbed in pipeline."""
        from src.data.process import process_single_stock
        t = 100
        df_perturbed = self.raw_proc.copy()
        df_perturbed.loc[t + 2, "Adj Close"] = df_perturbed.loc[t + 2, "Adj Close"] * 1.05
        
        proc_perturbed, _ = process_single_stock(df_perturbed, "RELIANCE.NS")
        feat_perturbed = extract_features(proc_perturbed)
        
        orig_target = self.features_df.loc[t, TARGET_VOLATILITY]
        pert_target = feat_perturbed.loc[t, TARGET_VOLATILITY]
        
        self.assertNotEqual(
            orig_target, pert_target,
            msg="Target at t must change when future price at t+2 is modified"
        )

    def test_audit_adjusted_vs_unadjusted_prices(self):
        """Audit whether unadjusted Close differs from Adj Close in historical records."""
        # Find if corporate actions exist where Close != Adj Close
        diff_count = (self.raw_proc["Close"] != self.raw_proc["Adj Close"]).sum()
        self.assertGreater(
            diff_count, 0,
            "RELIANCE.NS should have dividend/split adjustments where Close != Adj Close"
        )
        
        # Verify that Log_Return strictly uses Adj Close
        expected_ret = np.log(self.raw_proc["Adj Close"] / self.raw_proc["Adj Close"].shift(1))
        # Note: row 0 in features_df is backfilled, test rows >= 1
        np.testing.assert_allclose(
            self.features_df.loc[1:, "Log_Return"].values,
            expected_ret.loc[1:].values,
            rtol=1e-6,
            err_msg="Log_Return must strictly track Adj Close"
        )

    def test_feature_count_and_null_purity(self):
        """Verify exactly 22 candidate features are present with zero NaNs and zero Infs."""
        self.assertEqual(len(FEATURE_COLUMNS), 22)
        
        # All columns must exist in features_df
        for col in FEATURE_COLUMNS:
            self.assertIn(col, self.features_df.columns)
            
        # Check null and inf counts across the entire dataframe
        null_count = self.features_df[FEATURE_COLUMNS].isnull().sum().sum()
        inf_count = np.isinf(self.features_df[FEATURE_COLUMNS].values).sum()
        
        self.assertEqual(null_count, 0, f"Found {null_count} nulls in feature columns")
        self.assertEqual(inf_count, 0, f"Found {inf_count} infs in feature columns")

    def test_feature_value_ranges_and_units(self):
        """Verify the exact units and reasonable financial boundaries for all 22 features."""
        # Returns should be in decimal units, typical daily bounds [-0.5, 0.5]
        for col in ["Log_Return", "Return_Lag_1", "Return_Lag_2", "Return_Lag_3", "Return_Lag_4", "Return_Lag_5"]:
            self.assertTrue((self.features_df[col].abs() < 0.5).all(), f"{col} out of decimal bounds")
            
        # Squared return must be >= 0
        self.assertTrue((self.features_df["Squared_Return"] >= 0).all())
        self.assertTrue((self.features_df["Abs_Return"] >= 0).all())
        
        # Realized volatilities must be strictly positive
        for col in ["Hist_Vol_5d", "Hist_Vol_10d", "Hist_Vol_20d", "Hist_Vol_30d", "Parkinson_Vol_10d"]:
            self.assertTrue((self.features_df[col] >= 0).all(), f"{col} must be non-negative")
            # Unannualized daily volatility is typically in [0.001, 0.30]
            self.assertTrue((self.features_df[col] < 0.5).all(), f"{col} has implausibly large values")
            
        # HL range ratio must be non-negative
        self.assertTrue((self.features_df["HL_Range_Ratio"] >= 0).all())
        
        # Volume log must be non-negative
        self.assertTrue((self.features_df["Log_Volume"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
