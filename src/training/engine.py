"""Reproducible PyTorch training engine for volatility forecasting models.

Implements:
- Training and validation loops using Huber loss and AdamW optimizer.
- ReduceLROnPlateau learning-rate scheduling and gradient norm clipping.
- Validation-only early stopping and best-model checkpointing.
- CSV training history and JSON experiment configuration export.
- Strict isolation from test data (test split is never accessed here).
"""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from src.models import build_model
from src.torch_dataset import (
    TORCH_AVAILABLE,
    create_dataloaders,
    get_device,
    get_environment_info,
    set_seed,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn


@dataclass
class TrainingConfig:
    """Hyperparameter configuration for PyTorch volatility forecasting."""

    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.00001
    huber_delta: float = 1.0
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5
    min_lr: float = 1e-6
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 15
    min_delta: float = 0.00001
    seed: int = 42
    deterministic: bool = True
    prefer_mps: bool = True
    num_workers: int = 0
    model_kwargs: Dict[str, Any] = field(default_factory=dict)


class EarlyStopping:
    """Tracks validation loss and triggers stopping when improvement stalls."""

    def __init__(self, patience: int = 15, min_delta: float = 0.00001) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        if min_delta < 0.0:
            raise ValueError("min_delta must be >= 0.0")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.best_epoch: int = 0
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float, epoch: int) -> bool:
        """Update state with current validation loss; return True if improved."""
        if not math.isfinite(val_loss):
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.best_epoch = int(epoch)
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def train_one_epoch(
    model: "nn.Module",
    train_loader: Any,
    criterion: "nn.Module",
    optimizer: "torch.optim.Optimizer",
    device: "torch.device",
    grad_clip_norm: float = 1.0,
) -> float:
    """Run one training epoch and return sample-weighted average training loss."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for train_one_epoch().")

    model.train()
    total_loss = 0.0
    total_samples = 0

    for x_batch, y_batch in train_loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        preds = model(x_batch)
        loss = criterion(preds, y_batch)
        loss.backward()

        if grad_clip_norm is not None and grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)

        optimizer.step()

        batch_size = x_batch.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("train_loader produced zero samples.")
    return total_loss / total_samples


def validate_one_epoch(
    model: "nn.Module",
    val_loader: Any,
    criterion: "nn.Module",
    device: "torch.device",
) -> float:
    """Run validation pass without gradient tracking and return average loss."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for validate_one_epoch().")

    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            preds = model(x_batch)
            loss = criterion(preds, y_batch)

            batch_size = x_batch.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("val_loader produced zero samples.")
    return total_loss / total_samples


def save_checkpoint(
    checkpoint_path: Union[str, Path],
    model: "nn.Module",
    optimizer: "torch.optim.Optimizer",
    model_name: str,
    ticker: str,
    best_epoch: int,
    best_val_loss: float,
    config: TrainingConfig,
    env_info: Dict[str, Any],
) -> Path:
    """Save best model checkpoint with full reproducibility metadata."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for save_checkpoint().")

    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_name": model_name,
        "ticker": ticker,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "hyperparameters": asdict(config),
        "seed": int(config.seed),
        "environment": env_info,
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    model: Optional["nn.Module"] = None,
    optimizer: Optional["torch.optim.Optimizer"] = None,
    map_location: Union[str, "torch.device"] = "cpu",
) -> Dict[str, Any]:
    """Load a saved checkpoint and optionally restore model and optimizer states."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for load_checkpoint().")

    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def train_experiment(
    ticker: str,
    model_name: str,
    config: Optional[TrainingConfig] = None,
    sequences_dir: Union[str, Path] = Path("data/sequences"),
    checkpoints_dir: Union[str, Path] = Path("models/checkpoints"),
    histories_dir: Union[str, Path] = Path("reports/training_histories"),
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train and validate a single (ticker, model_name) experiment.

    Note on test-set isolation:
    ``create_dataloaders()`` constructs train, validation, and test DataLoaders
    from the pre-split archive. This function discards the test DataLoader
    immediately and never iterates over it or uses test labels/predictions for
    optimization, scheduling, early stopping, checkpointing, or metrics.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for train_experiment(). Run in Google Colab.")

    cfg = config or TrainingConfig()
    model_key = model_name.strip().lower()

    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = get_device(prefer_mps=cfg.prefer_mps)
    env_info = get_environment_info()

    # create_dataloaders() constructs test_loader alongside train/val loaders;
    # test_loader is immediately discarded and never iterated during training/validation.
    train_loader, val_loader, _unused_test_loader, _ = create_dataloaders(
        ticker=ticker,
        sequences_dir=sequences_dir,
        batch_size=cfg.batch_size,
        shuffle_train=True,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
    )
    del _unused_test_loader

    model = build_model(model_key, **cfg.model_kwargs).to(device)
    criterion = nn.HuberLoss(delta=cfg.huber_delta)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.scheduler_factor,
        patience=cfg.scheduler_patience,
        min_lr=cfg.min_lr,
    )
    early_stopper = EarlyStopping(
        patience=cfg.early_stopping_patience,
        min_delta=cfg.min_delta,
    )

    ckpt_path = Path(checkpoints_dir) / ticker / f"{model_key}_best.pt"
    hist_dir = Path(histories_dir)
    hist_dir.mkdir(parents=True, exist_ok=True)
    history_csv_path = hist_dir / f"{ticker}_{model_key}_history.csv"
    config_json_path = hist_dir / f"{ticker}_{model_key}_config.json"

    history_rows: List[Dict[str, Union[int, float]]] = []
    stopping_reason = f"max_epochs_{cfg.epochs}"

    for epoch in range(1, cfg.epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip_norm=cfg.grad_clip_norm,
        )
        val_loss = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise RuntimeError(
                f"Non-finite loss detected for {ticker} | {model_key} at epoch {epoch}: "
                f"train_loss={train_loss}, val_loss={val_loss}."
            )

        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": current_lr,
        })

        scheduler.step(val_loss)
        improved = early_stopper.step(val_loss, epoch)
        if improved:
            save_checkpoint(
                checkpoint_path=ckpt_path,
                model=model,
                optimizer=optimizer,
                model_name=model_key,
                ticker=ticker,
                best_epoch=epoch,
                best_val_loss=val_loss,
                config=cfg,
                env_info=env_info,
            )

        if verbose and (epoch == 1 or epoch % 10 == 0 or improved or early_stopper.should_stop):
            marker = " *best*" if improved else ""
            print(
                f"[{ticker} | {model_key}] Epoch {epoch:03d}/{cfg.epochs} | "
                f"Train={train_loss:.6f} | Val={val_loss:.6f} | LR={current_lr:.2e}{marker}"
            )

        if early_stopper.should_stop:
            stopping_reason = f"early_stopping_patience_{cfg.early_stopping_patience}"
            if verbose:
                print(
                    f"[{ticker} | {model_key}] Early stopping at epoch {epoch} "
                    f"(best epoch {early_stopper.best_epoch}, best val={early_stopper.best_loss:.6f})."
                )
            break

    if early_stopper.best_epoch < 1 or not ckpt_path.exists() or not math.isfinite(early_stopper.best_loss):
        raise RuntimeError(
            f"Training finished for {ticker} | {model_key} without producing a valid best checkpoint."
        )

    # Restore best validation-loss weights into the model without overwriting the checkpoint file
    load_checkpoint(ckpt_path, model=model, map_location=device)

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(history_csv_path, index=False)

    experiment_summary = {
        "status": "completed",
        "ticker": ticker,
        "model_name": model_key,
        "device": str(device),
        "hyperparameters": asdict(cfg),
        "best_epoch": early_stopper.best_epoch,
        "best_val_loss": early_stopper.best_loss,
        "best_checkpoint_restored": True,
        "epochs_completed": len(history_rows),
        "stopping_reason": stopping_reason,
        "checkpoint_path": str(ckpt_path),
        "history_path": str(history_csv_path),
        "environment": env_info,
    }
    with open(config_json_path, "w") as f:
        json.dump(experiment_summary, f, indent=2)

    return experiment_summary
