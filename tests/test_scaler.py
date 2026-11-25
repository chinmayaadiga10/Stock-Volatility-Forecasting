"""Unit tests for StandardScaler parameter fitting and partition isolation (Part 2.E).

Verifies:
1. Saved scaler parameters (mean_, scale_, var_) match independent manual calculations on training slice.
2. Confirm validation and test observations were strictly EXCLUDED from scaler fitting.
3. Verify that the scaler transformation is applied consistently to all partitions.
"""

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from src.features import FEATURE_COLUMNS, TICKERS


class TestScalerVerification(unittest.TestCase):
    def test_scaler_matches_training_slice_only(self):
        """Verify scaler parameters match manual calculations on training observations exclusively."""
        for ticker in TICKERS:
            # Load feature dataset
            feat_df = pd.read_csv(PROJECT_ROOT / "data" / "features" / f"{ticker}_features.csv")
            
            # Load metadata to get exact train end index
            seq_data = np.load(PROJECT_ROOT / "data" / "sequences" / f"{ticker}_sequences.npz", allow_pickle=True)
            train_last_date = seq_data["dates_train"][-1]
            train_end_idx = feat_df[feat_df["Date"] == train_last_date].index[0]
            
            # Manual calculation on training slice (rows 0 to train_end_idx)
            train_slice = feat_df.loc[:train_end_idx, FEATURE_COLUMNS]
            manual_mean = train_slice.mean(axis=0).values
            manual_var = train_slice.var(axis=0, ddof=0).values
            manual_scale = np.sqrt(manual_var)
            
            # Load saved scaler
            scaler_path = PROJECT_ROOT / "models" / "scalers" / f"{ticker}_scaler.joblib"
            self.assertTrue(scaler_path.exists(), f"Missing scaler at {scaler_path}")
            scaler = joblib.load(scaler_path)
            
            # 1. Compare mean
            np.testing.assert_allclose(
                scaler.mean_, manual_mean, rtol=1e-5, atol=1e-6,
                err_msg=f"{ticker} scaler.mean_ does not match training slice mean"
            )
            
            # 2. Compare scale
            np.testing.assert_allclose(
                scaler.scale_, manual_scale, rtol=1e-5, atol=1e-6,
                err_msg=f"{ticker} scaler.scale_ does not match training slice scale"
            )
            
            # 3. Compare var
            np.testing.assert_allclose(
                scaler.var_, manual_var, rtol=1e-5, atol=1e-6,
                err_msg=f"{ticker} scaler.var_ does not match training slice variance"
            )
            
            # 4. Prove that full dataset (train + val + test) mean is significantly different
            full_mean = feat_df[FEATURE_COLUMNS].mean(axis=0).values
            mean_diff = np.linalg.norm(scaler.mean_ - full_mean)
            self.assertGreater(
                mean_diff, 1e-3,
                f"{ticker}: Scaler mean suspiciously matches full dataset mean! Possible leakage."
            )

    def test_consistent_application_to_partitions(self):
        """Verify that X_val and X_test in sequences match scaler.transform."""
        for ticker in TICKERS[:2]:
            feat_df = pd.read_csv(PROJECT_ROOT / "data" / "features" / f"{ticker}_features.csv")
            feat_df["Date"] = pd.to_datetime(feat_df["Date"]).dt.strftime("%Y-%m-%d")
            
            scaler = joblib.load(PROJECT_ROOT / "models" / "scalers" / f"{ticker}_scaler.joblib")
            expected_scaled = scaler.transform(feat_df[FEATURE_COLUMNS])
            
            seq_data = np.load(PROJECT_ROOT / "data" / "sequences" / f"{ticker}_sequences.npz", allow_pickle=True)
            
            for part in ["train", "val", "test"]:
                X = seq_data[f"X_{part}"]
                dates = seq_data[f"dates_{part}"]
                
                # Check sample 0 in this partition
                origin_date = dates[0]
                row_idx = feat_df[feat_df["Date"] == origin_date].index[0]
                expected_window = expected_scaled[row_idx - 29 : row_idx + 1]
                
                np.testing.assert_allclose(
                    X[0], expected_window, rtol=1e-5, atol=1e-6,
                    err_msg=f"{ticker} {part} sequence does not match scaler.transform"
                )


if __name__ == "__main__":
    unittest.main()
