"""Unit tests for Stage 5.1 PyTorch volatility forecasting architectures.

Local Environment Note:
PyTorch is intentionally NOT installed in the local Python 3.14.0 environment.
- Factory validation tests for unsupported names run locally.
- All PyTorch forward/backward/shape/positivity/gradient tests run in Google Colab
  and are cleanly skipped locally via unittest.skipUnless(TORCH_AVAILABLE, ...).
"""

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    GRUVolatilityModel,
    LSTMVolatilityModel,
    TORCH_AVAILABLE,
    TransformerVolatilityModel,
    build_model,
)


class TestVolatilityModels(unittest.TestCase):
    def test_build_model_rejects_unsupported_name(self):
        """Unsupported model names must raise ValueError even without PyTorch."""
        with self.assertRaises(ValueError):
            build_model("cnn_invalid")
        with self.assertRaises(ValueError):
            build_model("")

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_factory_instantiates_all_supported_models_case_insensitive(self):
        """Model factory must instantiate LSTM, GRU, and Transformer case-insensitively."""
        m_lstm = build_model("LSTM")
        m_gru = build_model("Gru")
        m_trans = build_model("Transformer")

        self.assertIsInstance(m_lstm, LSTMVolatilityModel)
        self.assertIsInstance(m_gru, GRUVolatilityModel)
        self.assertIsInstance(m_trans, TransformerVolatilityModel)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_output_shape_positivity_and_finiteness_across_batch_sizes(self):
        """Verify (B,) shape, strictly positive outputs, and finite values for B in {1, 8, 32}."""
        import torch

        torch.manual_seed(42)
        for name in ("lstm", "gru", "transformer"):
            model = build_model(name)
            model.eval()
            for batch_size in (1, 8, 32):
                x = torch.randn(batch_size, 30, 22)
                with torch.no_grad():
                    y_pred = model(x)

                self.assertEqual(
                    y_pred.shape, (batch_size,),
                    f"{name} output shape mismatch for batch_size={batch_size}",
                )
                self.assertTrue(
                    torch.isfinite(y_pred).all().item(),
                    f"{name} produced NaN/Inf for batch_size={batch_size}",
                )
                self.assertTrue(
                    (y_pred > 0.0).all().item(),
                    f"{name} produced non-positive output for batch_size={batch_size}",
                )

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_backward_pass_and_non_null_gradients(self):
        """Verify backward propagation succeeds and all trainable parameters receive gradients."""
        import torch
        import torch.nn as nn

        torch.manual_seed(42)
        criterion = nn.MSELoss()

        for name in ("lstm", "gru", "transformer"):
            model = build_model(name)
            model.train()
            x = torch.randn(8, 30, 22)
            target = torch.rand(8) * 0.05 + 0.01

            model.zero_grad()
            pred = model(x)
            loss = criterion(pred, target)
            loss.backward()

            for param_name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(
                        param.grad,
                        f"{name} parameter '{param_name}' has None gradient",
                    )
                    self.assertTrue(
                        torch.isfinite(param.grad).all().item(),
                        f"{name} parameter '{param_name}' has non-finite gradient",
                    )

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_configurable_constructor_parameters(self):
        """Verify custom constructor hyperparameters work for all three models."""
        import torch

        x = torch.randn(4, 15, 10)

        m_lstm = build_model("lstm", input_size=10, hidden_size=32, num_layers=1, dropout=0.1, head_hidden_size=16)
        m_gru = build_model("gru", input_size=10, hidden_size=32, num_layers=1, dropout=0.1, head_hidden_size=16)
        m_trans = build_model(
            "transformer", input_size=10, d_model=32, nhead=2, num_layers=1,
            dim_feedforward=64, dropout=0.1, max_seq_len=15, head_hidden_size=16,
        )

        for m in (m_lstm, m_gru, m_trans):
            out = m(x)
            self.assertEqual(out.shape, (4,))
            self.assertTrue((out > 0.0).all().item())


if __name__ == "__main__":
    unittest.main()
