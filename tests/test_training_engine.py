"""Unit tests for Stage 5.2 PyTorch training engine and experiment runner.

Local Environment Note:
PyTorch is intentionally NOT installed in the local Python 3.14.0 environment.
- TrainingConfig and EarlyStopping unit tests run locally.
- PyTorch epoch, validation, checkpointing, history, and runner tests run in
  Google Colab and are skipped locally via unittest.skipUnless(TORCH_AVAILABLE, ...).
"""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch
from typing import Optional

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
        """Verify absolute best tracking and min_delta-based patience."""
        es = EarlyStopping(patience=3, min_delta=0.001)

        self.assertTrue(es.step(0.50, epoch=1))
        self.assertEqual(es.best_epoch, 1)
        self.assertAlmostEqual(es.best_loss, 0.50)
        self.assertFalse(es.should_stop)

        # Small improvement: update absolute best, but do not reset patience.
        self.assertTrue(es.step(0.4995, epoch=2))
        self.assertEqual(es.best_epoch, 2)
        self.assertAlmostEqual(es.best_loss, 0.4995)
        self.assertEqual(es.counter, 1)
        self.assertFalse(es.should_stop)

        # No improvement: patience continues.
        self.assertFalse(es.step(0.51, epoch=3))
        self.assertEqual(es.counter, 2)
        self.assertFalse(es.should_stop)

        # Third consecutive insignificant epoch triggers stopping.
        self.assertFalse(es.step(0.52, epoch=4))
        self.assertTrue(es.should_stop)

        # The absolute best remains correctly tracked.
        self.assertEqual(es.best_epoch, 2)
        self.assertAlmostEqual(es.best_loss, 0.4995)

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
    def test_non_finite_batch_loss_rejected_before_optimizer_step(self):
        """Verify non-finite batch loss raises RuntimeError before backward() or optimizer.step()."""
        import torch
        from src.models import build_model
        from src.torch_dataset import create_dataloaders

        with tempfile.TemporaryDirectory() as tmpdir:
            seq_dir = Path(tmpdir) / "sequences"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            train_loader, _, _, _ = create_dataloaders("SYNTH.NS", sequences_dir=seq_dir, batch_size=16)
            model = build_model("lstm")
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            device = torch.device("cpu")

            def nan_criterion(preds, targets):
                return torch.tensor(float("nan"), requires_grad=True)

            with patch.object(optimizer, "step", wraps=optimizer.step) as spy_step:
                with self.assertRaises(RuntimeError):
                    train_one_epoch(model, train_loader, nan_criterion, optimizer, device)
                spy_step.assert_not_called()

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_non_finite_gradient_rejected_before_optimizer_step(self):
        """Verify non-finite gradients raise RuntimeError before optimizer.step()."""
        import torch
        import torch.nn as nn
        from src.models import build_model
        from src.torch_dataset import create_dataloaders

        with tempfile.TemporaryDirectory() as tmpdir:
            seq_dir = Path(tmpdir) / "sequences"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            train_loader, _, _, _ = create_dataloaders("SYNTH.NS", sequences_dir=seq_dir, batch_size=16)
            model = build_model("gru")
            criterion = nn.HuberLoss(delta=1.0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            device = torch.device("cpu")

            # Inject a hook on the first parameter to corrupt its gradient to Inf
            first_param = next(model.parameters())
            handle = first_param.register_hook(lambda grad: torch.full_like(grad, float("inf")))
            try:
                with patch.object(optimizer, "step", wraps=optimizer.step) as spy_step:
                    with self.assertRaises(RuntimeError):
                        train_one_epoch(model, train_loader, criterion, optimizer, device, grad_clip_norm=1.0)
                    spy_step.assert_not_called()
            finally:
                handle.remove()

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_stale_artifacts_not_misrepresented_on_failed_rerun(self):
        """Verify failed rerun preserves prior artifacts while updating _status.json to failed."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            seq_dir = tmp / "sequences"
            ckpt_dir = tmp / "checkpoints"
            hist_dir = tmp / "histories"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            cfg = TrainingConfig(epochs=2, batch_size=16, early_stopping_patience=2, seed=42)
            res1 = run_single_experiment(
                ticker="SYNTH.NS", model_name="lstm", config=cfg,
                sequences_dir=seq_dir, checkpoints_dir=ckpt_dir, histories_dir=hist_dir, verbose=False,
            )
            self.assertEqual(res1["status"], "completed")
            ckpt_bytes_before = Path(res1["checkpoint_path"]).read_bytes()

            # Second run fails on epoch 1 with NaN validation loss
            with patch.object(engine_mod, "validate_one_epoch", return_value=float("nan")):
                res2 = run_single_experiment(
                    ticker="SYNTH.NS", model_name="lstm", config=cfg,
                    sequences_dir=seq_dir, checkpoints_dir=ckpt_dir, histories_dir=hist_dir, verbose=False,
                )

            self.assertEqual(res2["status"], "failed")
            # Prior completed checkpoint was NOT overwritten or deleted
            self.assertEqual(Path(res1["checkpoint_path"]).read_bytes(), ckpt_bytes_before)

            # Status file clearly reflects failed current run with exact run_id
            with open(hist_dir / "SYNTH.NS_lstm_status.json") as f:
                status_doc = json.load(f)
            self.assertEqual(status_doc["status"], "failed")
            self.assertEqual(status_doc["run_id"], res2["run_id"])
            self.assertNotEqual(status_doc["run_id"], res1["run_id"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_deterministic_execution_across_all_models(self):
        """Verify deterministic execution produces identical weights/loss for LSTM, GRU, Transformer."""
        from src.models import build_model

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            seq_dir = tmp / "sequences"
            seq_dir.mkdir()
            _create_synthetic_archive(seq_dir, "SYNTH.NS")

            cfg = TrainingConfig(epochs=2, batch_size=16, early_stopping_patience=2, seed=42, deterministic=True)
            for model_name in ("lstm", "gru", "transformer"):
                res_a = train_experiment(
                    "SYNTH.NS", model_name, config=cfg, sequences_dir=seq_dir,
                    checkpoints_dir=tmp / "ckpt_a", histories_dir=tmp / "hist_a", verbose=False,
                )
                res_b = train_experiment(
                    "SYNTH.NS", model_name, config=cfg, sequences_dir=seq_dir,
                    checkpoints_dir=tmp / "ckpt_b", histories_dir=tmp / "hist_b", verbose=False,
                )
                self.assertAlmostEqual(res_a["best_val_loss"], res_b["best_val_loss"], places=7)
                ckpt_a = load_checkpoint(res_a["checkpoint_path"], map_location="cpu")
                ckpt_b = load_checkpoint(res_b["checkpoint_path"], map_location="cpu")
                for k in ckpt_a["model_state_dict"]:
                    np.testing.assert_allclose(
                        ckpt_a["model_state_dict"][k].numpy(),
                        ckpt_b["model_state_dict"][k].numpy(),
                        rtol=1e-6, atol=1e-7,
                    )

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_runner_handles_failure_without_marking_completed(self):
        """Verify run_single_experiment reports failed status on invalid model."""
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_single_experiment("RELIANCE.NS", "invalid_arch", histories_dir=Path(tmpdir), verbose=False)
            self.assertEqual(res["status"], "failed")
            self.assertIn("error", res)

    def _run_mocked_train_experiment(
        self,
        tmp: Path,
        deterministic: bool = True,
        device_type: str = "cpu",
        extra_patches: Optional[list] = None,
        initial_det_enabled: bool = False,
        initial_warn_only: bool = False,
        initial_cudnn_det: bool = False,
        initial_cudnn_bench: bool = False,
    ):
        """Run train_experiment with lightweight mocks so reliability tests run without PyTorch."""
        import src.training.engine as engine_mod

        class FakeCudnn:
            def __init__(self, deterministic_val: bool, benchmark_val: bool):
                self.deterministic = deterministic_val
                self.benchmark = benchmark_val

        class FakeTorch:
            def __init__(self):
                self.det_enabled = initial_det_enabled
                self.warn_only = initial_warn_only
                self.calls = []
                self.backends = types.SimpleNamespace(
                    cudnn=FakeCudnn(initial_cudnn_det, initial_cudnn_bench)
                )
                self.optim = types.SimpleNamespace(
                    AdamW=lambda *a, **kw: MagicMock(param_groups=[{"lr": 0.001}]),
                    lr_scheduler=types.SimpleNamespace(ReduceLROnPlateau=lambda *a, **kw: MagicMock()),
                )

            def use_deterministic_algorithms(self, mode: bool, warn_only: bool = False):
                self.calls.append(("use_deterministic_algorithms", mode, warn_only))
                self.det_enabled = bool(mode)
                self.warn_only = bool(warn_only)

            def are_deterministic_algorithms_enabled(self):
                return self.det_enabled

            def is_deterministic_algorithms_warn_only_enabled(self):
                return self.warn_only

        fake_torch = FakeTorch()
        fake_nn = types.SimpleNamespace(HuberLoss=lambda **kw: MagicMock())
        call_order = []

        def fake_set_seed(seed, deterministic=True):
            call_order.append(("set_seed", os.environ.get("CUBLAS_WORKSPACE_CONFIG")))
            if deterministic:
                fake_torch.backends.cudnn.deterministic = True
                fake_torch.backends.cudnn.benchmark = False

        def fake_get_device(prefer_mps=True):
            call_order.append(("get_device", os.environ.get("CUBLAS_WORKSPACE_CONFIG")))
            return types.SimpleNamespace(type=device_type)

        def fake_save_ckpt(checkpoint_path, **kwargs):
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            Path(checkpoint_path).write_text(
                json.dumps({"best_epoch": kwargs["best_epoch"], "model_name": kwargs["model_name"]}),
                encoding="utf-8",
            )
            return Path(checkpoint_path)

        def fake_load_ckpt(checkpoint_path, model=None, optimizer=None, map_location="cpu"):
            return json.loads(Path(checkpoint_path).read_text(encoding="utf-8"))

        fake_model = MagicMock()
        fake_model.to.return_value = fake_model

        patches = [
            patch.object(engine_mod, "TORCH_AVAILABLE", True),
            patch.object(engine_mod, "torch", fake_torch, create=True),
            patch.object(engine_mod, "nn", fake_nn, create=True),
            patch.object(engine_mod, "set_seed", side_effect=fake_set_seed),
            patch.object(engine_mod, "get_device", side_effect=fake_get_device),
            patch.object(engine_mod, "get_environment_info", return_value={"torch_available": False}),
            patch.object(engine_mod, "create_dataloaders", return_value=(MagicMock(), MagicMock(), MagicMock(), {})),
            patch.object(engine_mod, "build_model", return_value=fake_model),
            patch.object(engine_mod, "train_one_epoch", return_value=0.1),
            patch.object(engine_mod, "validate_one_epoch", return_value=0.05),
            patch.object(engine_mod, "save_checkpoint", side_effect=fake_save_ckpt),
            patch.object(engine_mod, "load_checkpoint", side_effect=fake_load_ckpt),
        ]
        if extra_patches:
            patches.extend(extra_patches)

        cfg = TrainingConfig(epochs=1, batch_size=16, early_stopping_patience=2, seed=42, deterministic=deterministic)
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            summary = engine_mod.train_experiment(
                ticker="SYNTH.NS",
                model_name="lstm",
                config=cfg,
                sequences_dir=tmp / "sequences",
                checkpoints_dir=tmp / "checkpoints",
                histories_dir=tmp / "histories",
                verbose=False,
            )
        return summary, fake_torch, call_order

    def test_deterministic_then_nondeterministic_resets_global_settings(self):
        """Verify deterministic=True restores pre-existing settings (including cuDNN) and deterministic=False disables them."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
                # Use non-default initial states (cudnn.benchmark=True, det_enabled=True, warn_only=True)
                # to prove exact restoration rather than merely matching False defaults.
                summary_det, fake_torch_det, call_order = self._run_mocked_train_experiment(
                    tmp,
                    deterministic=True,
                    device_type="cuda",
                    initial_det_enabled=True,
                    initial_warn_only=True,
                    initial_cudnn_det=False,
                    initial_cudnn_bench=True,
                )
                # CUBLAS_WORKSPACE_CONFIG must be set before set_seed / get_device
                self.assertEqual(call_order[0], ("set_seed", ":4096:8"))
                self.assertEqual(call_order[1], ("get_device", ":4096:8"))
                self.assertEqual(summary_det["deterministic_mode"], "strict")
                self.assertTrue(summary_det["strict_determinism"])
                # Exact pre-experiment settings restored after deterministic run
                self.assertTrue(fake_torch_det.det_enabled)
                self.assertTrue(fake_torch_det.warn_only)
                self.assertFalse(fake_torch_det.backends.cudnn.deterministic)
                self.assertTrue(fake_torch_det.backends.cudnn.benchmark)

            # MPS warn_only must not claim strict determinism
            summary_mps, fake_torch_mps, _ = self._run_mocked_train_experiment(
                tmp, deterministic=True, device_type="mps"
            )
            self.assertIn(("use_deterministic_algorithms", True, True), fake_torch_mps.calls)
            self.assertEqual(summary_mps["deterministic_mode"], "warn_only")
            self.assertFalse(summary_mps["strict_determinism"])
            self.assertFalse(fake_torch_mps.det_enabled)
            self.assertFalse(fake_torch_mps.backends.cudnn.deterministic)

            # Non-deterministic run explicitly disables deterministic algorithms & cudnn.deterministic
            # even if global state was previously deterministic.
            summary_nondet, fake_torch_nondet, _ = self._run_mocked_train_experiment(
                tmp,
                deterministic=False,
                device_type="cuda",
                initial_det_enabled=True,
                initial_warn_only=False,
                initial_cudnn_det=True,
                initial_cudnn_bench=False,
            )
            self.assertIn(("use_deterministic_algorithms", False, False), fake_torch_nondet.calls)
            self.assertEqual(summary_nondet["deterministic_mode"], "disabled")
            self.assertFalse(summary_nondet["strict_determinism"])

            # Verify restoration of warn_only even when prev_det_alg=False
            _, fake_torch_warn_restore, _ = self._run_mocked_train_experiment(
                tmp,
                deterministic=True,
                device_type="cpu",
                initial_det_enabled=False,
                initial_warn_only=True,
            )
            self.assertIn(("use_deterministic_algorithms", False, True), fake_torch_warn_restore.calls)
            self.assertFalse(fake_torch_warn_restore.det_enabled)
            self.assertTrue(fake_torch_warn_restore.warn_only)

            # Incompatible CUBLAS_WORKSPACE_CONFIG must not claim strict CUDA determinism
            with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":0:0"}, clear=False):
                summary_bad_cublas, _, _ = self._run_mocked_train_experiment(
                    tmp, deterministic=True, device_type="cuda"
                )
                self.assertEqual(summary_bad_cublas["deterministic_mode"], "best_effort")
                self.assertFalse(summary_bad_cublas["strict_determinism"])

            # Verify restoration when setup fails after set_seed() mutates cuDNN flags
            failing_torch = None
            def failing_get_device(prefer_mps=True):
                raise RuntimeError("device init failed")

            with self.assertRaises(RuntimeError):
                self._run_mocked_train_experiment(
                    tmp,
                    deterministic=True,
                    device_type="cuda",
                    initial_det_enabled=False,
                    initial_warn_only=False,
                    initial_cudnn_det=False,
                    initial_cudnn_bench=True,
                    extra_patches=[patch.object(engine_mod, "get_device", side_effect=failing_get_device)],
                )

            # Also verify via direct spy on a FakeTorch instance when get_device fails
            class StateTracker:
                det_enabled = False
                warn_only = False
                class backends:
                    class cudnn:
                        deterministic = False
                        benchmark = True
                @staticmethod
                def use_deterministic_algorithms(mode, warn_only=False):
                    StateTracker.det_enabled = bool(mode)
                    StateTracker.warn_only = bool(warn_only)
                @staticmethod
                def are_deterministic_algorithms_enabled():
                    return StateTracker.det_enabled
                @staticmethod
                def is_deterministic_algorithms_warn_only_enabled():
                    return StateTracker.warn_only

            def mutating_set_seed(seed, deterministic=True):
                if deterministic:
                    StateTracker.backends.cudnn.deterministic = True
                    StateTracker.backends.cudnn.benchmark = False

            with patch.object(engine_mod, "TORCH_AVAILABLE", True), \
                 patch.object(engine_mod, "torch", StateTracker, create=True), \
                 patch.object(engine_mod, "set_seed", side_effect=mutating_set_seed), \
                 patch.object(engine_mod, "get_device", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    engine_mod.train_experiment(
                        "SYNTH.NS", "lstm",
                        config=TrainingConfig(epochs=1, deterministic=True),
                        sequences_dir=tmp / "sequences",
                        checkpoints_dir=tmp / "checkpoints",
                        histories_dir=tmp / "histories",
                        verbose=False,
                    )
            self.assertFalse(StateTracker.det_enabled)
            self.assertFalse(StateTracker.backends.cudnn.deterministic)
            self.assertTrue(StateTracker.backends.cudnn.benchmark)

    def test_atomic_checkpoint_promotion_preserves_previous_on_failure(self):
        """Verify _atomic_copy_replace preserves existing checkpoint if copy or os.replace fails."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            staged = tmp / "staged.pt"
            dest = tmp / "checkpoints" / "SYNTH.NS" / "lstm_best.pt"
            dest.parent.mkdir(parents=True, exist_ok=True)

            staged.write_bytes(b"NEW_CHECKPOINT")
            dest.write_bytes(b"PREVIOUS_VALID_CHECKPOINT")

            # Failure during copy2
            with patch.object(shutil, "copy2", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    engine_mod._atomic_copy_replace(staged, dest)
            self.assertEqual(dest.read_bytes(), b"PREVIOUS_VALID_CHECKPOINT")
            self.assertEqual(list(dest.parent.glob("*.tmp")), [])

            # Failure during os.replace
            with patch.object(os, "replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    engine_mod._atomic_copy_replace(staged, dest)
            self.assertEqual(dest.read_bytes(), b"PREVIOUS_VALID_CHECKPOINT")
            self.assertEqual(list(dest.parent.glob("*.tmp")), [])

    def test_successful_checkpoint_promotion_moves_staged_checkpoint(self):
        """Verify successful atomic promotion moves the staged checkpoint to destination."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            summary, _, _ = self._run_mocked_train_experiment(tmp, deterministic=True, device_type="cpu")
            ckpt_path = Path(summary["checkpoint_path"])
            self.assertTrue(ckpt_path.exists())
            loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["model_name"], "lstm")
            self.assertEqual(loaded["best_epoch"], 1)
            self.assertEqual(list(ckpt_path.parent.glob("*.tmp")), [])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed locally (executes in Google Colab)")
    def test_genuine_torch_checkpoint_promotion_and_load(self):
        """Verify real torch.save() -> _atomic_copy_replace() -> torch.load() roundtrip."""
        import torch
        import src.training.engine as engine_mod
        from src.models import build_model

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            staged = tmp / "staged.pt"
            dest = tmp / "checkpoints" / "SYNTH.NS" / "lstm_best.pt"
            model = build_model("lstm")
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            cfg = TrainingConfig(epochs=1, seed=42)

            engine_mod.save_checkpoint(
                checkpoint_path=staged,
                model=model,
                optimizer=optimizer,
                model_name="lstm",
                ticker="SYNTH.NS",
                best_epoch=1,
                best_val_loss=0.05,
                config=cfg,
                env_info={"torch_available": True},
            )
            engine_mod._atomic_copy_replace(staged, dest)
            restored = build_model("lstm")
            ckpt = load_checkpoint(dest, model=restored, map_location="cpu")
            self.assertEqual(ckpt["model_name"], "lstm")
            self.assertEqual(ckpt["best_epoch"], 1)

    def test_failed_rerun_does_not_corrupt_previous_artifacts(self):
        """Verify promotion failure rolls back prior artifacts and preserves previous completed run."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            summary1, _, _ = self._run_mocked_train_experiment(tmp, deterministic=True, device_type="cpu")
            ckpt_path = Path(summary1["checkpoint_path"])
            hist_path = Path(summary1["history_path"])
            cfg_path = tmp / "histories" / "SYNTH.NS_lstm_config.json"
            status_path = tmp / "histories" / "SYNTH.NS_lstm_status.json"

            ckpt_before = ckpt_path.read_bytes()
            hist_before = hist_path.read_bytes()
            cfg_before = cfg_path.read_bytes()
            status_before = status_path.read_bytes()

            orig_atomic_copy = engine_mod._atomic_copy_replace
            calls = {"count": 0}

            def fail_on_config_promotion(src, dst):
                calls["count"] += 1
                if dst == cfg_path:
                    raise OSError("simulated promotion failure")
                return orig_atomic_copy(src, dst)

            with patch.object(engine_mod, "_atomic_copy_replace", side_effect=fail_on_config_promotion):
                with self.assertRaises(OSError):
                    self._run_mocked_train_experiment(tmp, deterministic=True, device_type="cpu")

            self.assertEqual(ckpt_path.read_bytes(), ckpt_before)
            self.assertEqual(hist_path.read_bytes(), hist_before)
            self.assertEqual(cfg_path.read_bytes(), cfg_before)
            self.assertEqual(status_path.read_bytes(), status_before)

    def test_failed_experiment_status_uses_consistent_run_id(self):
        """Verify run_single_experiment passes run_id to train_experiment and records the same run_id on failure."""
        import src.training.runner as runner_mod

        captured = {}

        def failing_train_experiment(*args, **kwargs):
            captured["run_id"] = kwargs.get("run_id")
            raise RuntimeError("training failed mid-run")

        with tempfile.TemporaryDirectory() as tmpdir:
            hist_dir = Path(tmpdir) / "histories"
            with patch.object(runner_mod, "train_experiment", side_effect=failing_train_experiment):
                res = runner_mod.run_single_experiment(
                    ticker="SYNTH.NS",
                    model_name="lstm",
                    histories_dir=hist_dir,
                    verbose=False,
                )

            self.assertIsNotNone(captured.get("run_id"))
            self.assertEqual(res["status"], "failed")
            self.assertEqual(res["run_id"], captured["run_id"])
            self.assertEqual(res["error"], "RuntimeError: training failed mid-run")

            status_doc = json.loads((hist_dir / "SYNTH.NS_lstm_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status_doc["status"], "failed")
            self.assertEqual(status_doc["run_id"], captured["run_id"])
            self.assertEqual(status_doc["latest_attempt"]["run_id"], captured["run_id"])
            self.assertEqual(status_doc["latest_attempt"]["status"], "failed")
            self.assertIsNone(status_doc["latest_successful_run"])

    def test_failure_status_write_error_does_not_mask_original_exception(self):
        """Verify status-writing errors preserve the original training exception type and message."""
        import src.training.runner as runner_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            hist_dir = Path(tmpdir) / "histories"
            with patch.object(runner_mod, "train_experiment", side_effect=ValueError("original training failure")), \
                 patch.object(runner_mod, "_atomic_write_json", side_effect=PermissionError("disk read-only")):
                res = runner_mod.run_single_experiment(
                    ticker="SYNTH.NS",
                    model_name="gru",
                    histories_dir=hist_dir,
                    verbose=False,
                )

            self.assertEqual(res["status"], "failed")
            self.assertEqual(res["error"], "ValueError: original training failure")
            self.assertEqual(res["status_write_error"], "PermissionError: disk read-only")

    def test_completed_status_written_only_after_artifacts_promoted(self):
        """Verify completed _status.json is written last, only after checkpoint, history, and config are promoted."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            events = []
            orig_copy = engine_mod._atomic_copy_replace
            orig_write_json = engine_mod._atomic_write_json

            def spy_copy(src, dst):
                events.append(("promote", dst.name))
                return orig_copy(src, dst)

            def spy_write_json(dst, payload):
                events.append(("status", dst.name, payload.get("status")))
                return orig_write_json(dst, payload)

            self._run_mocked_train_experiment(
                tmp,
                deterministic=True,
                device_type="cpu",
                extra_patches=[
                    patch.object(engine_mod, "_atomic_copy_replace", side_effect=spy_copy),
                    patch.object(engine_mod, "_atomic_write_json", side_effect=spy_write_json),
                ],
            )

            self.assertEqual(
                events,
                [
                    ("promote", "lstm_best.pt"),
                    ("promote", "SYNTH.NS_lstm_history.csv"),
                    ("promote", "SYNTH.NS_lstm_config.json"),
                    ("status", "SYNTH.NS_lstm_status.json", "completed"),
                ],
            )

    def test_completed_status_write_failure_rolls_back_previous_artifacts(self):
        """Verify completed-status write failure restores all previous artifacts."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            summary1, _, _ = self._run_mocked_train_experiment(tmp, deterministic=True, device_type="cpu")
            ckpt_path = Path(summary1["checkpoint_path"])
            hist_path = Path(summary1["history_path"])
            cfg_path = tmp / "histories" / "SYNTH.NS_lstm_config.json"
            status_path = tmp / "histories" / "SYNTH.NS_lstm_status.json"

            ckpt_before = ckpt_path.read_bytes()
            hist_before = hist_path.read_bytes()
            cfg_before = cfg_path.read_bytes()
            status_before = status_path.read_bytes()

            with self.assertRaises(PermissionError):
                self._run_mocked_train_experiment(
                    tmp,
                    deterministic=True,
                    device_type="cpu",
                    extra_patches=[
                        patch.object(engine_mod, "_atomic_write_json", side_effect=PermissionError("status write failed")),
                    ],
                )

            self.assertEqual(ckpt_path.read_bytes(), ckpt_before)
            self.assertEqual(hist_path.read_bytes(), hist_before)
            self.assertEqual(cfg_path.read_bytes(), cfg_before)
            self.assertEqual(status_path.read_bytes(), status_before)

    def test_completed_status_write_failure_removes_newly_created_artifacts(self):
        """Verify newly created artifacts are removed when completed-status write fails on a fresh run."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_path = tmp / "checkpoints" / "SYNTH.NS" / "lstm_best.pt"
            hist_path = tmp / "histories" / "SYNTH.NS_lstm_history.csv"
            cfg_path = tmp / "histories" / "SYNTH.NS_lstm_config.json"
            status_path = tmp / "histories" / "SYNTH.NS_lstm_status.json"

            with self.assertRaises(OSError):
                self._run_mocked_train_experiment(
                    tmp,
                    deterministic=True,
                    device_type="cpu",
                    extra_patches=[
                        patch.object(engine_mod, "_atomic_write_json", side_effect=OSError("status disk full")),
                    ],
                )

            self.assertFalse(ckpt_path.exists())
            self.assertFalse(hist_path.exists())
            self.assertFalse(cfg_path.exists())
            self.assertFalse(status_path.exists())

    def test_rollback_failure_is_surfaced_without_masking_original_error(self):
        """Verify rollback errors are surfaced clearly and preserve the original exception as __cause__."""
        import src.training.engine as engine_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            self._run_mocked_train_experiment(tmp, deterministic=True, device_type="cpu")

            orig_copy = engine_mod._atomic_copy_replace
            call_count = {"n": 0}

            def fail_on_rollback(src, dst):
                call_count["n"] += 1
                # First 3 calls are forward promotions; 4th call is the first rollback restore
                if call_count["n"] >= 4:
                    raise OSError("rollback I/O failure")
                return orig_copy(src, dst)

            with self.assertRaises(RuntimeError) as ctx:
                self._run_mocked_train_experiment(
                    tmp,
                    deterministic=True,
                    device_type="cpu",
                    extra_patches=[
                        patch.object(engine_mod, "_atomic_copy_replace", side_effect=fail_on_rollback),
                        patch.object(engine_mod, "_atomic_write_json", side_effect=PermissionError("status write failed")),
                    ],
                )

            msg = str(ctx.exception)
            self.assertIn("PermissionError: status write failed", msg)
            self.assertIn("rollback I/O failure", msg)
            self.assertIsInstance(ctx.exception.__cause__, PermissionError)


if __name__ == "__main__":
    unittest.main()
