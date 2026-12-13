"""Unit tests for Stage 5.2 PyTorch training engine and experiment runner.

Local Environment Note:
PyTorch is intentionally NOT installed in the local Python 3.14.0 environment.
- TrainingConfig and EarlyStopping unit tests run locally.
- PyTorch epoch, validation, checkpointing, history, and runner tests run in
  Google Colab and are skipped locally via unittest.skipUnless(TORCH_AVAILABLE, ...).
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.training import (
    TORCH_AVAILABLE,
    EarlyStopping,
    TrainingConfig,
    load_checkpoint,
    run_single_experiment,
    train_experiment,
    train_one_epoch,
    validate_one_epoch,
)


def _create_synthetic_archive(seq_dir: Path, ticker: str = "SYNTH.NS") -> None:
    """Create a minimal valid .npz and metadata JSON archive for testing."""
    rng = np.random.default_rng(42)
    X_train = rng.normal(0, 1, size=(48, 30, 22)).astype(np.float32)
    y_train = np.abs(rng.normal(0.03, 0.01, size=(48,))).astype(np.float32)
    rv_train = (y_train ** 2).astype(np.float32)
    dates_train = np.array([f"2020-01-{i+1:02d}" for i in range(48)])

    X_val = rng.normal(0, 1, size=(16, 30, 22)).astype(np.float32)
    y_val = np.abs(rng.normal(0.03, 0.01, size=(16,))).astype(np.float32)
    rv_val = (y_val ** 2).astype(np.float32)
    dates_val = np.array([f"2021-01-{i+1:02d}" for i in range(16)])

    X_test = rng.normal(0, 1, size=(16, 30, 22)).astype(np.float32)
    y_test = np.abs(rng.normal(0.03, 0.01, size=(16,))).astype(np.float32)
    rv_test = (y_test ** 2).astype(np.float32)
    dates_test = np.array([f"2022-01-{i+1:02d}" for i in range(16)])

    np.savez_compressed(
        seq_dir / f"{ticker}_sequences.npz",
        X_train=X_train, y_train=y_train, rv_train=rv_train, dates_train=dates_train,
        X_val=X_val, y_val=y_val, rv_val=rv_val, dates_val=dates_val,
        X_test=X_test, y_test=y_test, rv_test=rv_test, dates_test=dates_test,
    )
    with open(seq_dir / f"{ticker}_metadata.json", "w") as f:
        json.dump({"ticker": ticker, "lookback_window": 30, "num_features": 22}, f)


class TestTrainingEngine(unittest.TestCase):
    def test_training_config_defaults(self):
        """Verify TrainingConfig default hyperparameters match Stage 5.2 specification."""
        cfg = TrainingConfig()
        self.assertEqual(cfg.epochs, 100)
        self.assertEqual(cfg.batch_size, 32)
        self.assertAlmostEqual(cfg.learning_rate, 0.001)
        self.assertAlmostEqual(cfg.weight_decay, 0.00001)
        self.assertEqual(cfg.early_stopping_patience, 15)
        self.assertAlmostEqual(cfg.min_delta, 0.00001)
        self.assertAlmostEqual(cfg.grad_clip_norm, 1.0)
        self.assertEqual(cfg.seed, 42)

    def test_early_stopping_logic(self):
        """Verify EarlyStopping tracks best epoch and triggers after patience epochs."""
        es = EarlyStopping(patience=3, min_delta=0.001)
        self.assertTrue(es.step(0.50, epoch=1))
        self.assertEqual(es.best_epoch, 1)
        self.assertFalse(es.should_stop)

        # Insufficient improvement (< min_delta)
        self.assertFalse(es.step(0.4995, epoch=2))
        self.assertFalse(es.should_stop)
        self.assertFalse(es.step(0.51, epoch=3))
        self.assertFalse(es.should_stop)
        self.assertFalse(es.step(0.52, epoch=4))
        self.assertTrue(es.should_stop)
        self.assertEqual(es.best_epoch, 1)
        self.assertAlmostEqual(es.best_loss, 0.50)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_train_and_validate_one_epoch(self):
        """Verify train_one_epoch and validate_one_epoch execute and return finite losses."""
        import torch
        import torch.nn as nn
        from src.models import build_model
        from src.torch_dataset import create_dataloaders

        with tempfile.TemporaryDirectory() as tmpdir:
            seq_dir = Path(tmpdir) / "sequences"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            train_loader, val_loader, _, _ = create_dataloaders("SYNTH.NS", sequences_dir=seq_dir, batch_size=16)
            model = build_model("lstm")
            criterion = nn.HuberLoss(delta=1.0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
            device = torch.device("cpu")

            tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, grad_clip_norm=1.0)
            va_loss = validate_one_epoch(model, val_loader, criterion, device)

            self.assertTrue(np.isfinite(tr_loss) and tr_loss >= 0.0)
            self.assertTrue(np.isfinite(va_loss) and va_loss >= 0.0)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_checkpoint_history_and_factory_compatibility(self):
        """Verify train_experiment saves best checkpoint, CSV history, and JSON config for all 3 models."""
        from src.models import build_model

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            seq_dir = tmp / "sequences"
            ckpt_dir = tmp / "checkpoints"
            hist_dir = tmp / "histories"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            cfg = TrainingConfig(epochs=3, batch_size=16, early_stopping_patience=2, seed=42)

            for model_name in ("lstm", "gru", "transformer"):
                summary = train_experiment(
                    ticker="SYNTH.NS",
                    model_name=model_name,
                    config=cfg,
                    sequences_dir=seq_dir,
                    checkpoints_dir=ckpt_dir,
                    histories_dir=hist_dir,
                    verbose=False,
                )
                self.assertEqual(summary["status"], "completed")

                ckpt_path = Path(summary["checkpoint_path"])
                self.assertTrue(ckpt_path.exists())

                # Verify checkpoint contents and restoration
                restored_model = build_model(model_name)
                ckpt = load_checkpoint(ckpt_path, model=restored_model, map_location="cpu")
                for key in (
                    "model_state_dict", "optimizer_state_dict", "model_name",
                    "ticker", "best_epoch", "best_val_loss", "hyperparameters",
                    "seed", "environment",
                ):
                    self.assertIn(key, ckpt)

                # Verify CSV history
                hist_df = pd.read_csv(summary["history_path"])
                self.assertEqual(list(hist_df.columns), ["epoch", "train_loss", "val_loss", "learning_rate"])
                self.assertGreaterEqual(len(hist_df), 1)

                # Verify JSON config
                cfg_json = hist_dir / f"SYNTH.NS_{model_name}_config.json"
                self.assertTrue(cfg_json.exists())
                with open(cfg_json) as f:
                    saved_cfg = json.load(f)
                self.assertEqual(saved_cfg["model_name"], model_name)
                self.assertEqual(saved_cfg["ticker"], "SYNTH.NS")

    def test_early_stopping_ignores_non_finite_val_loss(self):
        """Verify EarlyStopping never treats NaN or Inf validation loss as an improvement."""
        es = EarlyStopping(patience=2, min_delta=0.00001)
        self.assertTrue(es.step(0.10, epoch=1))
        self.assertFalse(es.step(float("nan"), epoch=2))
        self.assertFalse(es.step(float("inf"), epoch=3))
        self.assertTrue(es.should_stop)
        self.assertEqual(es.best_epoch, 1)
        self.assertAlmostEqual(es.best_loss, 0.10)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_best_checkpoint_restored_after_training(self):
        """Verify train_experiment restores best-epoch weights rather than final-epoch weights."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            seq_dir = tmp / "sequences"
            ckpt_dir = tmp / "checkpoints"
            hist_dir = tmp / "histories"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            # Epoch 1 improves (0.05), Epoch 2 & 3 worsen (0.20, 0.30)
            val_losses = iter([0.05, 0.20, 0.30])
            restored_models = []
            orig_load = engine_mod.load_checkpoint

            def spy_load(path, model=None, optimizer=None, map_location="cpu"):
                res = orig_load(path, model=model, optimizer=optimizer, map_location=map_location)
                if model is not None:
                    restored_models.append({k: v.detach().clone() for k, v in model.state_dict().items()})
                return res

            cfg = TrainingConfig(epochs=3, batch_size=16, early_stopping_patience=5, seed=42)
            with patch.object(engine_mod, "validate_one_epoch", side_effect=lambda *a, **kw: next(val_losses)), \
                 patch.object(engine_mod, "load_checkpoint", side_effect=spy_load):
                summary = train_experiment(
                    ticker="SYNTH.NS",
                    model_name="lstm",
                    config=cfg,
                    sequences_dir=seq_dir,
                    checkpoints_dir=ckpt_dir,
                    histories_dir=hist_dir,
                    verbose=False,
                )

            self.assertEqual(summary["best_epoch"], 1)
            self.assertTrue(summary["best_checkpoint_restored"])
            self.assertEqual(len(restored_models), 1)

            saved_ckpt = orig_load(summary["checkpoint_path"], map_location="cpu")
            self.assertEqual(saved_ckpt["best_epoch"], 1)
            for k, tensor in saved_ckpt["model_state_dict"].items():
                self.assertTrue(
                    np.allclose(restored_models[0][k].cpu().numpy(), tensor.cpu().numpy()),
                    f"Restored parameter '{k}' does not match best checkpoint.",
                )

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_non_finite_validation_loss_fails_experiment(self):
        """Verify NaN validation loss aborts training and runner marks the experiment failed."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            seq_dir = tmp / "sequences"
            ckpt_dir = tmp / "checkpoints"
            hist_dir = tmp / "histories"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            cfg = TrainingConfig(epochs=3, batch_size=16, early_stopping_patience=2, seed=42)
            with patch.object(engine_mod, "validate_one_epoch", return_value=float("nan")):
                res = run_single_experiment(
                    ticker="SYNTH.NS",
                    model_name="lstm",
                    config=cfg,
                    sequences_dir=seq_dir,
                    checkpoints_dir=ckpt_dir,
                    histories_dir=hist_dir,
                    verbose=False,
                )

            self.assertEqual(res["status"], "failed")
            self.assertIn("Non-finite", res["error"])
            self.assertFalse((hist_dir / "SYNTH.NS_lstm_config.json").exists())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_no_test_loader_iteration_during_training(self):
        """Verify train_experiment never iterates over test_loader."""
        import src.training.engine as engine_mod
        from src.torch_dataset import create_dataloaders as orig_create_dataloaders

        class ForbiddenTestLoader:
            def __iter__(self):
                raise AssertionError("test_loader must never be iterated during training!")
            def __len__(self):
                raise AssertionError("test_loader length must not be accessed during training!")

        def guarded_create_dataloaders(*args, **kwargs):
            tr, va, _, meta = orig_create_dataloaders(*args, **kwargs)
            return tr, va, ForbiddenTestLoader(), meta

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            seq_dir = tmp / "sequences"
            ckpt_dir = tmp / "checkpoints"
            hist_dir = tmp / "histories"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            cfg = TrainingConfig(epochs=2, batch_size=16, early_stopping_patience=2, seed=42)
            with patch.object(engine_mod, "create_dataloaders", side_effect=guarded_create_dataloaders):
                summary = train_experiment(
                    ticker="SYNTH.NS",
                    model_name="gru",
                    config=cfg,
                    sequences_dir=seq_dir,
                    checkpoints_dir=ckpt_dir,
                    histories_dir=hist_dir,
                    verbose=False,
                )
            self.assertEqual(summary["status"], "completed")

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_runner_handles_failure_without_marking_completed(self):
        """Verify run_single_experiment reports failed status on invalid model."""
        res = run_single_experiment("RELIANCE.NS", "invalid_arch", verbose=False)
        self.assertEqual(res["status"], "failed")
        self.assertIn("error", res)


if __name__ == "__main__":
    unittest.main()
