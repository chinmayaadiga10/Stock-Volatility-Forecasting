"""Time-series chronological data partitioning with purge/embargo boundaries.

Partition Configuration:
- Training: ~70% (2,028 sequence origins)
- Validation: ~15% (430 sequence origins)
- Testing: ~15% (430 sequence origins)
- Purge / Embargo: 5 trading days at Train-Val boundary (5 samples)
- Purge / Embargo: 5 trading days at Val-Test boundary (5 samples)
Total Candidate Origins: 2,898 (indices 29 to 2926)

Strict Zero-Overlap Guarantee:
The 5-day forward target for origin t requires returns from t+1 to t+5.
Purging 5 trading days between partitions ensures that returns contributing to
training targets never overlap with returns contributing to validation or test targets.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd


@dataclass
class PartitionInfo:
    name: str
    start_idx: int
    end_idx: int
    num_samples: int
    start_date: str
    end_date: str
    target_start_date: str
    target_end_date: str


@dataclass
class SplitMetadata:
    ticker: str
    lookback_window: int
    forecast_horizon: int
    total_raw_records: int
    eligible_origins: int
    train: Dict
    purge_1_samples: int
    val: Dict
    purge_2_samples: int
    test: Dict
    overlap_detected: bool


def compute_partitions(df: pd.DataFrame, ticker: str, lookback: int = 30, horizon: int = 5) -> Tuple[Dict[str, PartitionInfo], int, int]:
    """Calculate chronological partition indices and audit purge boundaries."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    
    # Eligible forecast origins: must have `lookback - 1` preceding rows and `horizon` succeeding rows
    valid_target_indices = df[df["Target_Forward_Volatility_5d"].notnull()].index
    first_eligible = lookback - 1  # index 29 for lookback=30
    last_eligible = valid_target_indices.max()  # index 2926
    
    total_eligible = last_eligible - first_eligible + 1  # 2898
    
    # Partition allocation
    n_train = 2028  # ~70% (69.98%)
    n_purge = horizon  # 5 trading days
    n_val = 430    # ~15% (14.84%)
    n_test = 430   # ~15% (14.84%)
    
    # Train boundaries
    train_start = first_eligible
    train_end = train_start + n_train - 1
    
    # Purge 1: train_end + 1 to train_end + n_purge
    val_start = train_end + n_purge + 1
    val_end = val_start + n_val - 1
    
    # Purge 2: val_end + 1 to val_end + n_purge
    test_start = val_end + n_purge + 1
    test_end = test_start + n_test - 1
    
    assert test_end == last_eligible, f"Expected test_end {last_eligible}, got {test_end}"
    
    # Audit target return date ranges
    # For forecast origin t, forward returns are rows t+1 to t+horizon
    def get_info(name: str, s_idx: int, e_idx: int) -> PartitionInfo:
        return PartitionInfo(
            name=name,
            start_idx=s_idx,
            end_idx=e_idx,
            num_samples=e_idx - s_idx + 1,
            start_date=df.loc[s_idx, "Date"].strftime("%Y-%m-%d"),
            end_date=df.loc[e_idx, "Date"].strftime("%Y-%m-%d"),
            target_start_date=df.loc[s_idx + 1, "Date"].strftime("%Y-%m-%d"),
            target_end_date=df.loc[e_idx + horizon, "Date"].strftime("%Y-%m-%d")
        )
        
    train_info = get_info("train", train_start, train_end)
    val_info = get_info("val", val_start, val_end)
    test_info = get_info("test", test_start, test_end)
    
    # Overlap Audit
    # Train target end date must be strictly before Val target start date
    train_target_max_date = df.loc[train_end + horizon, "Date"]
    val_target_min_date = df.loc[val_start + 1, "Date"]
    overlap_1 = train_target_max_date >= val_target_min_date
    
    val_target_max_date = df.loc[val_end + horizon, "Date"]
    test_target_min_date = df.loc[test_start + 1, "Date"]
    overlap_2 = val_target_max_date >= test_target_min_date
    
    has_overlap = overlap_1 or overlap_2
    if has_overlap:
        raise ValueError(f"Partition target overlap detected for {ticker}! Overlap1={overlap_1}, Overlap2={overlap_2}")
        
    partitions = {
        "train": train_info,
        "val": val_info,
        "test": test_info
    }
    
    return partitions, n_purge, n_purge
