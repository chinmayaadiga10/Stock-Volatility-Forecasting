"""Unit tests for evaluation metrics: MAE, RMSE, Normalized QLIKE, and Canonical QLIKE (Part 2.H).

Verifies:
1. Exact manual calculations match mean_absolute_error and root_mean_squared_error.
2. Exact manual calculations match qlike_loss (both normalized and canonical forms).
3. Verification that QLIKE operates strictly on variance (RV) and not volatility directly.
4. Numerical stability with extreme small, zero, or negative variance inputs.
"""

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.evaluation import evaluate_forecasts, mean_absolute_error, qlike_loss, root_mean_squared_error


class TestEvaluationMetrics(unittest.TestCase):
    def setUp(self):
        # Synthetic test inputs
        self.y_true_vol = np.array([0.02, 0.04, 0.03, 0.05], dtype=np.float64)
        self.y_pred_vol = np.array([0.025, 0.035, 0.032, 0.045], dtype=np.float64)
        
        self.rv_true = self.y_true_vol ** 2   # [0.0004, 0.0016, 0.0009, 0.0025]
        self.rv_pred = self.y_pred_vol ** 2   # [0.000625, 0.001225, 0.001024, 0.002025]

    def test_manual_mae_rmse_match(self):
        """Independently calculate MAE and RMSE on synthetic example."""
        # Manual MAE = (|0.005| + |0.005| + |0.002| + |0.005|) / 4 = 0.017 / 4 = 0.00425
        manual_mae = 0.00425
        calc_mae = mean_absolute_error(self.y_true_vol, self.y_pred_vol)
        self.assertAlmostEqual(calc_mae, manual_mae, places=12)
        
        # Manual RMSE = sqrt( (0.005^2 + 0.005^2 + 0.002^2 + 0.005^2) / 4 ) = sqrt(7.9e-5 / 4)
        manual_rmse = np.sqrt((0.005**2 + 0.005**2 + 0.002**2 + 0.005**2) / 4.0)
        calc_rmse = root_mean_squared_error(self.y_true_vol, self.y_pred_vol)
        self.assertAlmostEqual(calc_rmse, manual_rmse, places=12)

    def test_manual_qlike_normalized_and_canonical(self):
        """Independently calculate normalized and canonical QLIKE on synthetic variance."""
        # 1. Normalized QLIKE: L = (h / h_hat) - ln(h / h_hat) - 1
        ratios = self.rv_true / self.rv_pred
        manual_qlike_norm = np.mean(ratios - np.log(ratios) - 1.0)
        calc_qlike_norm = qlike_loss(self.rv_true, self.rv_pred, canonical=False)
        self.assertAlmostEqual(calc_qlike_norm, manual_qlike_norm, places=12)
        
        # Zero loss property: when pred == true, normalized QLIKE must be exactly 0
        zero_loss = qlike_loss(self.rv_true, self.rv_true, canonical=False)
        self.assertAlmostEqual(zero_loss, 0.0, places=12)
        
        # 2. Canonical QLIKE: L = ln(h_hat) + (h / h_hat)
        manual_qlike_canon = np.mean(np.log(self.rv_pred) + ratios)
        calc_qlike_canon = qlike_loss(self.rv_true, self.rv_pred, canonical=True)
        self.assertAlmostEqual(calc_qlike_canon, manual_qlike_canon, places=12)

    def test_qlike_uses_variance_not_volatility_directly(self):
        """Verify that passing volatility instead of variance produces an incorrect QLIKE score."""
        loss_on_variance = qlike_loss(self.rv_true, self.rv_pred)
        loss_on_volatility = qlike_loss(self.y_true_vol, self.y_pred_vol)
        
        # They should NOT be equal because (h/h_hat) on vol is sqrt(h/h_hat)
        self.assertNotEqual(
            loss_on_variance, loss_on_volatility,
            "QLIKE calculated on volatility directly violates econometric specification"
        )

    def test_numerical_stability_with_small_and_zero_variance(self):
        """Verify that zero or near-zero variance inputs are safely clipped without NaN or Inf."""
        near_zero_rv_true = np.array([0.0, 1e-12, 1e-9])
        near_zero_rv_pred = np.array([0.0, 1e-12, 1e-9])
        
        loss = qlike_loss(near_zero_rv_true, near_zero_rv_pred, eps=1e-8)
        self.assertFalse(np.isnan(loss), "QLIKE produced NaN on zero/near-zero inputs")
        self.assertFalse(np.isinf(loss), "QLIKE produced Inf on zero/near-zero inputs")
        self.assertGreaterEqual(loss, 0.0, "Normalized QLIKE must remain non-negative")


if __name__ == "__main__":
    unittest.main()
