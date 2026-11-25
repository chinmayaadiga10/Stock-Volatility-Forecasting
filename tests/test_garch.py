"""Unit tests for GARCH(1,1) baseline forecasting model (Part 2.G).

Verifies:
1. Return scaling from decimal to percentage and back to decimal variance.
2. Direct replication of forecasts using the arch package with historical cutoffs.
3. Verification that 5 individual conditional variance forecasts are summed correctly.
4. Target and forecast share identical decimal variance and volatility units.
"""

import os
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

from arch import arch_model
import numpy as np
import pandas as pd


class TestGARCHVerification(unittest.TestCase):
    def test_direct_arch_forecast_replication_reliance(self):
        """Replicate GARCH(1,1) forecast directly using arch package at selected test dates."""
        pred_file = PROJECT_ROOT / "data" / "predictions" / "garch_predictions_RELIANCE.NS.csv"
        self.assertTrue(pred_file.exists(), "Missing GARCH predictions file for RELIANCE")
        pred_df = pd.read_csv(pred_file)
        
        feat_df = pd.read_csv(PROJECT_ROOT / "data" / "features" / "RELIANCE.NS_features.csv")
        feat_df["Date"] = pd.to_datetime(feat_df["Date"]).dt.strftime("%Y-%m-%d")
        
        # Test step 0 and step 100
        test_steps = [0, 100]
        for step in test_steps:
            target_date = pred_df.loc[step, "Date"]
            row_idx = feat_df[feat_df["Date"] == target_date].index[0]
            
            # Historical returns strictly up to row_idx
            hist_returns_pct = feat_df.loc[:row_idx, "Log_Return"].values * 100.0
            
            # Independent arch model fit
            model = arch_model(hist_returns_pct, p=1, q=1, mean="Zero", vol="Garch", dist="Normal")
            res = model.fit(disp="off")
            forecast = res.forecast(horizon=5)
            
            # 5 individual conditional variances
            step_variances_pct = forecast.variance.iloc[-1].values
            self.assertEqual(len(step_variances_pct), 5, "Expected 5 conditional step variances")
            
            # Cumulative 5-day variance in %^2
            fwd_var_pct = float(np.sum(step_variances_pct))
            
            # Decimal conversion
            expected_var_dec = fwd_var_pct / 10000.0
            expected_vol_dec = float(np.sqrt(expected_var_dec))
            
            saved_var = pred_df.loc[step, "Pred_GARCH_RV_5d"]
            saved_vol = pred_df.loc[step, "Pred_GARCH_Vol_5d"]
            
            self.assertAlmostEqual(
                expected_var_dec, saved_var, places=8,
                msg=f"GARCH variance mismatch at step {step} ({target_date})"
            )
            self.assertAlmostEqual(
                expected_vol_dec, saved_vol, places=8,
                msg=f"GARCH volatility mismatch at step {step} ({target_date})"
            )

    def test_variance_and_volatility_units_consistency(self):
        """Verify target and forecast units are consistently in decimal scale."""
        pred_file = PROJECT_ROOT / "data" / "predictions" / "garch_predictions_RELIANCE.NS.csv"
        pred_df = pd.read_csv(pred_file)
        
        # Target actual volatility is decimal (~0.01 to 0.08)
        self.assertTrue((pred_df["Target_Actual_Vol_5d"] < 0.30).all())
        self.assertTrue((pred_df["Target_Actual_Vol_5d"] > 0.001).all())
        
        # Forecast volatility is decimal (~0.01 to 0.08)
        self.assertTrue((pred_df["Pred_GARCH_Vol_5d"] < 0.30).all())
        self.assertTrue((pred_df["Pred_GARCH_Vol_5d"] > 0.001).all())
        
        # Variance = Volatility^2
        np.testing.assert_allclose(
            pred_df["Pred_GARCH_Vol_5d"] ** 2,
            pred_df["Pred_GARCH_RV_5d"],
            rtol=1e-5, atol=1e-8,
            err_msg="Pred_GARCH_RV_5d must exactly equal Pred_GARCH_Vol_5d squared"
        )


if __name__ == "__main__":
    unittest.main()
