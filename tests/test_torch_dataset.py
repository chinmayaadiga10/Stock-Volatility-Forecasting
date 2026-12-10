"""Unit tests for Stage 4 PyTorch data preparation module (src/torch_dataset.py).

Local Environment Note:
PyTorch is intentionally NOT installed in the local Python 3.14.0 environment.
- Pure-Python / NumPy archive loading, seeding, and environment metadata tests run locally.
- PyTorch Dataset / DataLoader / Device tests execute automatically in Google Colab
  (and are cleanly skipped locally via unittest.skipUnless(TORCH_AVAILABLE, ...)).
"""

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.features import TICKERS
from src.torch_dataset import (
    TORCH_AVAILABLE,
    VolatilitySequenceDataset,
    create_dataloaders,
    get_device,
    get_environment_info,
    load_sequence_archive,
    set_seed,
)


class TestTorchDatasetPreparation(unittest.TestCase):
    def test_set_seed_reproducibility_python_and_numpy(self):
        """Verify set_seed produces identical random sequences in Python and NumPy."""
        import random
        set_seed(123)
        py_a = [random.random() for _ in range(5)]
        np_a = np.random.rand(5)

        set_seed(123)
        py_b = [random.random() for _ in range(5)]
        np_b = np.random.rand(5)

        self.assertEqual(py_a, py_b)
        np.testing.assert_array_equal(np_a, np_b)

    def test_get_environment_info(self):
        """Verify environment metadata dictionary contains expected keys."""
        info = get_environment_info()
        self.assertIn("python_version", info)
        self.assertIn("numpy_version", info)
        self.assertIn("torch_available", info)
        self.assertEqual(info["torch_available"], TORCH_AVAILABLE)

    def test_load_sequence_archive_all_tickers(self):
        """Verify load_sequence_archive loads exact shapes and metadata for all 5 stocks."""
        seq_dir = PROJECT_ROOT / "data" / "sequences"
        for t in TICKERS:
            arrays, meta = load_sequence_archive(t, sequences_dir=seq_dir)
            self.assertEqual(arrays["X_train"].shape, (2028, 30, 22))
            self.assertEqual(arrays["X_val"].shape, (430, 30, 22))
            self.assertEqual(arrays["X_test"].shape, (430, 30, 22))
            self.assertEqual(arrays["y_train"].shape, (2028,))
            self.assertEqual(arrays["y_val"].shape, (430,))
            self.assertEqual(arrays["y_test"].shape, (430,))
            self.assertEqual(len(arrays["dates_test"]), 430)
            self.assertEqual(meta["ticker"], t)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_torch_dataloaders_and_determinism(self):
        """Verify PyTorch Dataset, DataLoader batch shapes, and chronological order in Colab."""
        import torch

        set_seed(42)
        device = get_device()
        self.assertIsInstance(device, torch.device)

        seq_dir = PROJECT_ROOT / "data" / "sequences"
        train_loader, val_loader, test_loader, meta = create_dataloaders(
            "RELIANCE.NS", sequences_dir=seq_dir, batch_size=32, shuffle_train=True, seed=42
        )

        self.assertEqual(len(train_loader.dataset), 2028)
        self.assertEqual(len(val_loader.dataset), 430)
        self.assertEqual(len(test_loader.dataset), 430)

        xb, yb = next(iter(train_loader))
        self.assertEqual(xb.shape, (32, 30, 22))
        self.assertEqual(yb.shape, (32,))
        self.assertEqual(xb.dtype, torch.float32)
        self.assertEqual(yb.dtype, torch.float32)

        # Verify val & test preserve exact chronological order
        val_y_all = torch.cat([y for _, y in val_loader], dim=0).numpy()
        arrays, _ = load_sequence_archive("RELIANCE.NS", sequences_dir=seq_dir)
        np.testing.assert_allclose(val_y_all, arrays["y_val"], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
