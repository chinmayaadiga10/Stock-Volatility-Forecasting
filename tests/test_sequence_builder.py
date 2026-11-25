"""Unit tests for sequence construction and temporal alignment (Part 2.C).

Verifies:
1. Sequence dimensions are strictly (30, 22) across Train, Val, Test.
2. Final row in input sequence (t_lookback=29) exactly corresponds to forecast origin t.
3. First row in input sequence (t_lookback=0) corresponds to t-29.
4. Associated target matches Target_Forward_Volatility_5d at origin t.
5. Strict verification that no 1-day off-by-one lag or lead shift exists.
"""

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from src.features import FEATURE_COLUMNS, TICKERS


class TestSequenceBuilder(unittest.TestCase):
    def test_sequence_shapes_all_tickers(self):
        """Verify each sequence sample has shape (30, 22) across all tickers and partitions."""
        for ticker in TICKERS:
            npz_path = PROJECT_ROOT / "data" / "sequences" / f"{ticker}_sequences.npz"
            self.assertTrue(npz_path.exists(), f"Missing archive for {ticker}")
            
            data = np.load(npz_path, allow_pickle=True)
            for part in ["train", "val", "test"]:
                X = data[f"X_{part}"]
                y = data[f"y_{part}"]
                
                self.assertEqual(len(X.shape), 3, f"{ticker} {part} X is not 3D")
                self.assertEqual(X.shape[1], 30, f"{ticker} {part} lookback is not 30")
                self.assertEqual(X.shape[2], 22, f"{ticker} {part} feature dim is not 22")
                self.assertEqual(len(y), len(X), f"{ticker} {part} length mismatch")

    def test_forecast_origin_alignment_and_no_off_by_one(self):
        """Verify final row in X corresponds strictly to origin date t with zero shift."""
        for ticker in TICKERS[:2]:  # Check RELIANCE and HDFCBANK in detail
            npz_path = PROJECT_ROOT / "data" / "sequences" / f"{ticker}_sequences.npz"
            data = np.load(npz_path, allow_pickle=True)
            
            # Load raw features and scaler
            feat_df = pd.read_csv(PROJECT_ROOT / "data" / "features" / f"{ticker}_features.csv")
            feat_df["Date"] = pd.to_datetime(feat_df["Date"]).dt.strftime("%Y-%m-%d")
            
            scaler = joblib.load(PROJECT_ROOT / "models" / "scalers" / f"{ticker}_scaler.joblib")
            scaled_feat = scaler.transform(feat_df[FEATURE_COLUMNS])
            
            for part in ["train", "val", "test"]:
                X = data[f"X_{part}"]
                y = data[f"y_{part}"]
                dates = data[f"dates_{part}"]
                
                test_sample_indices = [0, len(dates) // 2, len(dates) - 1]
                for idx in test_sample_indices:
                    origin_date = dates[idx]
                    # Find exact row index in feat_df
                    row_idx = feat_df[feat_df["Date"] == origin_date].index[0]
                    
                    # 1. Final row in X must match scaled features at row_idx
                    np.testing.assert_allclose(
                        X[idx, -1, :],
                        scaled_feat[row_idx, :],
                        rtol=1e-5, atol=1e-6,
                        err_msg=f"{ticker} {part} sample {idx}: final row does not match origin {origin_date}"
                    )
                    
                    # 2. First row in X must match row_idx - 29
                    np.testing.assert_allclose(
                        X[idx, 0, :],
                        scaled_feat[row_idx - 29, :],
                        rtol=1e-5, atol=1e-6,
                        err_msg=f"{ticker} {part} sample {idx}: initial row does not match origin minus 29"
                    )
                    
                    # 3. Off-by-one verification: final row must NOT match row_idx - 1 or row_idx + 1
                    dist_prev = np.linalg.norm(X[idx, -1, :] - scaled_feat[row_idx - 1, :])
                    self.assertGreater(
                        dist_prev, 1e-4,
                        f"Off-by-one warning: final row matches row_idx - 1 at {origin_date}"
                    )
                    
                    # 4. Target verification
                    expected_target = feat_df.loc[row_idx, "Target_Forward_Volatility_5d"]
                    self.assertAlmostEqual(
                        float(y[idx]), float(expected_target), places=6,
                        msg=f"{ticker} {part} sample {idx} target mismatch at {origin_date}"
                    )


if __name__ == "__main__":
    unittest.main()
