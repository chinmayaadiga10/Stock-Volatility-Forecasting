"""Time-series 3D sequence constructor and preprocessor for deep learning models.

Constructs sliding windows:
- Input shape: (30 trading days, 22 features)
- Output target: 5-day forward realized volatility (scalar)
- Scaler: Scikit-learn StandardScaler fitted EXCLUSIVELY on training features
- Partitions: Train (~70%), Val (~15%), Test (~15%) with 5-day embargo/purge
- Storage: Compressed .npz files for fast transfer to Google Colab
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS, TARGET_VARIANCE, TARGET_VOLATILITY, TICKERS
from src.splitter import compute_partitions

FEATURES_DIR: Path = Path("data/features")
SEQUENCES_DIR: Path = Path("data/sequences")
SCALERS_DIR: Path = Path("models/scalers")


def build_sequences_for_stock(ticker: str, lookback: int = 30, horizon: int = 5) -> Dict[str, any]:
    """Construct 3D input sequences and target arrays for a single stock."""
    feat_file = FEATURES_DIR / f"{ticker}_features.csv"
    if not feat_file.exists():
        raise FileNotFoundError(f"Feature file not found: {feat_file}")
        
    df = pd.read_csv(feat_file)
    df["Date"] = pd.to_datetime(df["Date"])
    
    # 1. Compute chronological partitions and verify zero overlap
    partitions, purge_1, purge_2 = compute_partitions(df, ticker, lookback=lookback, horizon=horizon)
    train_info = partitions["train"]
    val_info = partitions["val"]
    test_info = partitions["test"]
    
    # 2. Fit Scaler EXCLUSIVELY on training data (rows 0 to train_info.end_idx)
    # This prevents any lookahead bias or validation/test data leakage.
    train_features_slice = df.loc[:train_info.end_idx, FEATURE_COLUMNS]
    scaler = StandardScaler()
    scaler.fit(train_features_slice)
    
    # Save fitted scaler
    SCALERS_DIR.mkdir(parents=True, exist_ok=True)
    scaler_path = SCALERS_DIR / f"{ticker}_scaler.joblib"
    joblib.dump(scaler, scaler_path)
    
    # Transform entire feature set with training-derived parameters (mean & scale)
    scaled_feature_matrix = scaler.transform(df[FEATURE_COLUMNS])
    
    # 3. Build 3D sequences: (num_samples, lookback, num_features)
    def extract_partition_data(p_info) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_list = []
        y_list = []
        rv_list = []
        date_list = []
        
        for t in range(p_info.start_idx, p_info.end_idx + 1):
            # 30-day lookback window up to and including forecast origin t
            window = scaled_feature_matrix[t - lookback + 1 : t + 1, :]
            target_vol = df.loc[t, TARGET_VOLATILITY]
            target_rv = df.loc[t, TARGET_VARIANCE]
            origin_date = df.loc[t, "Date"].strftime("%Y-%m-%d")
            
            X_list.append(window)
            y_list.append(target_vol)
            rv_list.append(target_rv)
            date_list.append(origin_date)
            
        return (
            np.array(X_list, dtype=np.float32),
            np.array(y_list, dtype=np.float32),
            np.array(rv_list, dtype=np.float32),
            np.array(date_list)
        )
        
    X_train, y_train, rv_train, dates_train = extract_partition_data(train_info)
    X_val, y_val, rv_val, dates_val = extract_partition_data(val_info)
    X_test, y_test, rv_test, dates_test = extract_partition_data(test_info)
    
    # 4. Save sequences to compressed .npz archive
    SEQUENCES_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = SEQUENCES_DIR / f"{ticker}_sequences.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        rv_train=rv_train,
        dates_train=dates_train,
        X_val=X_val,
        y_val=y_val,
        rv_val=rv_val,
        dates_val=dates_val,
        X_test=X_test,
        y_test=y_test,
        rv_test=rv_test,
        dates_test=dates_test
    )
    
    # 5. Metadata record
    meta = {
        "ticker": ticker,
        "lookback_window": lookback,
        "forecast_horizon": horizon,
        "num_features": len(FEATURE_COLUMNS),
        "feature_names": FEATURE_COLUMNS,
        "scaler_path": str(scaler_path),
        "npz_path": str(npz_path),
        "partitions": {
            "train": {
                "num_samples": len(X_train),
                "shape_X": list(X_train.shape),
                "shape_y": list(y_train.shape),
                "forecast_origin_start": str(dates_train[0]),
                "forecast_origin_end": str(dates_train[-1]),
                "target_return_start": train_info.target_start_date,
                "target_return_end": train_info.target_end_date,
            },
            "purge_1_samples": purge_1,
            "val": {
                "num_samples": len(X_val),
                "shape_X": list(X_val.shape),
                "shape_y": list(y_val.shape),
                "forecast_origin_start": str(dates_val[0]),
                "forecast_origin_end": str(dates_val[-1]),
                "target_return_start": val_info.target_start_date,
                "target_return_end": val_info.target_end_date,
            },
            "purge_2_samples": purge_2,
            "test": {
                "num_samples": len(X_test),
                "shape_X": list(X_test.shape),
                "shape_y": list(y_test.shape),
                "forecast_origin_start": str(dates_test[0]),
                "forecast_origin_end": str(dates_test[-1]),
                "target_return_start": test_info.target_start_date,
                "target_return_end": test_info.target_end_date,
            }
        }
    }
    
    meta_path = SEQUENCES_DIR / f"{ticker}_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
        
    print(f"Sequences built for {ticker}:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape} [{dates_train[0]} -> {dates_train[-1]}]")
    print(f"  Purge 1: {purge_1} samples")
    print(f"  Val:   X={X_val.shape}, y={y_val.shape} [{dates_val[0]} -> {dates_val[-1]}]")
    print(f"  Purge 2: {purge_2} samples")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape} [{dates_test[0]} -> {dates_test[-1]}]")
    print(f"  Archive saved: {npz_path}")
    
    return meta


def build_all_sequences() -> Dict[str, any]:
    """Build sequences for all five NSE tickers."""
    all_meta = {}
    for ticker in TICKERS:
        meta = build_sequences_for_stock(ticker)
        all_meta[ticker] = meta
        
    summary_path = SEQUENCES_DIR / "all_sequences_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_meta, f, indent=2)
        
    return all_meta


if __name__ == "__main__":
    build_all_sequences()
