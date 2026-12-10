"""Reusable PyTorch Dataset, DataLoader, and Reproducibility module.

Designed for Google Colab training across LSTM, GRU, and Transformer architectures.
Loads pre-verified, leak-free, scaled 3D sequence archives from data/sequences/.

Key Guarantees:
- Preserves chronological Train / Validation / Test partitions with 5-day purge.
- Never refits scalers or modifies sequence values.
- Preserves original forecast-origin date metadata and target realized variances (for QLIKE).
- Training DataLoader shuffles batches reproducibly via torch.Generator; Validation and
  Test DataLoaders strictly preserve chronological order (shuffle=False).
"""

import json
import os
import platform
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object  # type: ignore
    DataLoader = Any  # type: ignore


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set reproducible random seeds for Python, NumPy, and PyTorch (CPU & CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def get_device(prefer_mps: bool = False) -> "torch.device":
    """Detect the best available compute device (CUDA GPU, optional MPS, or CPU)."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for get_device(). Run this module in Google Colab.")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_environment_info() -> Dict[str, Any]:
    """Return hardware and software version metadata for experiment reproducibility."""
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_available": TORCH_AVAILABLE,
    }
    if TORCH_AVAILABLE:
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
    return info


def load_sequence_archive(
    ticker: str,
    sequences_dir: Union[str, Path] = Path("data/sequences"),
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load verified .npz sequence archive and JSON metadata for a given ticker."""
    seq_dir = Path(sequences_dir)
    npz_path = seq_dir / f"{ticker}_sequences.npz"
    meta_path = seq_dir / f"{ticker}_metadata.json"

    if not npz_path.exists():
        raise FileNotFoundError(f"Sequence archive not found: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Sequence metadata not found: {meta_path}")

    with np.load(npz_path, allow_pickle=True) as archive:
        arrays = {key: archive[key] for key in archive.files}

    with open(meta_path, "r") as f:
        metadata = json.load(f)

    return arrays, metadata


class VolatilitySequenceDataset(Dataset):
    """PyTorch Dataset wrapping pre-constructed (N, 30, 22) volatility sequences."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rv: Optional[np.ndarray] = None,
        dates: Optional[np.ndarray] = None,
        return_metadata: bool = False,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is not installed in this environment. "
                "VolatilitySequenceDataset requires PyTorch (intended for Google Colab)."
            )

        if len(X) != len(y):
            raise ValueError(f"Length mismatch: X has {len(X)} samples, y has {len(y)}.")
        if X.ndim != 3:
            raise ValueError(f"Expected 3D input X of shape (N, 30, 22), got {X.shape}.")

        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.rv = torch.as_tensor(rv, dtype=torch.float32) if rv is not None else None
        self.dates = list(dates) if dates is not None else None
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        if self.return_metadata:
            rv_val = self.rv[idx] if self.rv is not None else torch.tensor(float("nan"))
            date_val = self.dates[idx] if self.dates is not None else ""
            return self.X[idx], self.y[idx], rv_val, date_val
        return self.X[idx], self.y[idx]


def create_dataloaders(
    ticker: str,
    sequences_dir: Union[str, Path] = Path("data/sequences"),
    batch_size: int = 32,
    shuffle_train: bool = True,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    return_metadata: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Create reproducible Train, Validation, and Test DataLoaders for a stock.

    - Train DataLoader: Optional reproducible shuffling using torch.Generator(seed).
    - Val & Test DataLoaders: Strictly shuffle=False to preserve chronological evaluation order.
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is not installed in this environment. "
            "create_dataloaders() requires PyTorch (intended for Google Colab)."
        )

    arrays, metadata = load_sequence_archive(ticker=ticker, sequences_dir=sequences_dir)

    train_ds = VolatilitySequenceDataset(
        arrays["X_train"], arrays["y_train"], arrays.get("rv_train"), arrays.get("dates_train"),
        return_metadata=return_metadata,
    )
    val_ds = VolatilitySequenceDataset(
        arrays["X_val"], arrays["y_val"], arrays.get("rv_val"), arrays.get("dates_val"),
        return_metadata=return_metadata,
    )
    test_ds = VolatilitySequenceDataset(
        arrays["X_test"], arrays["y_test"], arrays.get("rv_test"), arrays.get("dates_test"),
        return_metadata=return_metadata,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        generator=generator if shuffle_train else None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    # Attach partition date arrays in metadata for convenient downstream evaluation
    metadata = dict(metadata)
    metadata["dates"] = {
        "train": arrays["dates_train"],
        "val": arrays["dates_val"],
        "test": arrays["dates_test"],
    }
    metadata["rv_test"] = arrays["rv_test"]

    return train_loader, val_loader, test_loader, metadata
