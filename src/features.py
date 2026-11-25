"""Feature engineering pipeline for stock market volatility forecasting.

Candidate Features:
A. Return Features:
   - Log_Return: r_t = ln(AdjClose_t / AdjClose_{t-1})
   - Return_Lag_1 .. 5: r_{t-1} to r_{t-5}
   - Abs_Return: |r_t|
   - Abs_Return_Lag_1: |r_{t-1}|
   - Squared_Return: r_t^2
   - Squared_Return_Lag_1: r_{t-1}^2

B. Historical Volatility Features:
   - Hist_Vol_5d: sqrt(sum_{k=0}^4 r_{t-k}^2)
   - Hist_Vol_10d: sqrt(sum_{k=0}^9 r_{t-k}^2)
   - Hist_Vol_20d: sqrt(sum_{k=0}^{19} r_{t-k}^2)
   - Hist_Vol_30d: sqrt(sum_{k=0}^{29} r_{t-k}^2)
   - Parkinson_Vol_10d: sqrt( 1 / (4 * ln(2) * 10) * sum_{k=0}^9 ln(High_{t-k} / Low_{t-k})^2 )

C. Price and Range Features:
   - HL_Range_Ratio: (High_t - Low_t) / Close_t
   - OC_Return: (Close_t - Open_t) / Open_t
   - Close_to_SMA10: AdjClose_t / SMA_10(AdjClose)_t - 1.0 (uses Adj Close to prevent split discontinuities)
   - Close_to_SMA30: AdjClose_t / SMA_30(AdjClose)_t - 1.0 (uses Adj Close to prevent split discontinuities)

D. Volume Features:
   - Volume_Pct_Change: (Volume_t - Volume_{t-1}) / Volume_{t-1}
   - Volume_to_SMA20: Volume_t / SMA_20(Volume)_t
   - Log_Volume: ln(Volume_t + 1)

STRICT CAUSALITY GUARANTEE:
All input features use information available at or before trading day t.
No forward-looking or future target information is included in any feature.
Warmup periods use causal expanding windows (min_periods=1) or zero-fill for undefined initial lags—never backward fill (bfill).
"""

from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

PROCESSED_DIR: Path = Path("data/processed")
FEATURES_DIR: Path = Path("data/features")

TICKERS: List[str] = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "TCS.NS"
]

FEATURE_COLUMNS: List[str] = [
    # A. Return features
    "Log_Return",
    "Return_Lag_1",
    "Return_Lag_2",
    "Return_Lag_3",
    "Return_Lag_4",
    "Return_Lag_5",
    "Abs_Return",
    "Abs_Return_Lag_1",
    "Squared_Return",
    "Squared_Return_Lag_1",
    # B. Historical volatility features
    "Hist_Vol_5d",
    "Hist_Vol_10d",
    "Hist_Vol_20d",
    "Hist_Vol_30d",
    "Parkinson_Vol_10d",
    # C. Price and range features
    "HL_Range_Ratio",
    "OC_Return",
    "Close_to_SMA10",
    "Close_to_SMA30",
    # D. Volume features
    "Volume_Pct_Change",
    "Volume_to_SMA20",
    "Log_Volume"
]

TARGET_VOLATILITY: str = "Target_Forward_Volatility_5d"
TARGET_VARIANCE: str = "Target_Forward_RV_5d"


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute candidate features strictly utilizing information available at or before day t."""
    feat = df.copy()
    feat["Date"] = pd.to_datetime(feat["Date"])
    feat = feat.sort_values("Date").reset_index(drop=True)
    
    # Base daily log return from Adjusted Close
    r = np.log(feat["Adj Close"] / feat["Adj Close"].shift(1))
    feat["Log_Return"] = r
    
    # A. Return features
    for lag in range(1, 6):
        feat[f"Return_Lag_{lag}"] = r.shift(lag)
        
    feat["Abs_Return"] = r.abs()
    feat["Abs_Return_Lag_1"] = r.abs().shift(1)
    feat["Squared_Return"] = r ** 2
    feat["Squared_Return_Lag_1"] = (r ** 2).shift(1)
    
    # B. Historical Volatility features (causal expanding warmup via min_periods=1, scaled to W-day horizon)
    # Note: At t=0, r2 is NaN (no prior price to compute return), so fillna(0.0) handles day 0.
    r2 = feat["Squared_Return"]
    feat["Hist_Vol_5d"] = np.sqrt(r2.rolling(window=5, min_periods=1).mean() * 5.0)
    feat["Hist_Vol_10d"] = np.sqrt(r2.rolling(window=10, min_periods=1).mean() * 10.0)
    feat["Hist_Vol_20d"] = np.sqrt(r2.rolling(window=20, min_periods=1).mean() * 20.0)
    feat["Hist_Vol_30d"] = np.sqrt(r2.rolling(window=30, min_periods=1).mean() * 30.0)
    
    # Parkinson range-based volatility (10-day rolling, causal expanding warmup via min_periods=1)
    hl_sq = np.log(feat["High"] / feat["Low"]) ** 2
    feat["Parkinson_Vol_10d"] = np.sqrt(hl_sq.rolling(window=10, min_periods=1).mean() / (4.0 * np.log(2.0)))
    
    # C. Price and range features
    # Intraday ratios (HL_Range_Ratio, OC_Return) use same-day unadjusted OHLC where split factors cancel.
    # Multi-day moving average ratios (Close_to_SMA10, Close_to_SMA30) use Adj Close to avoid split jumps.
    feat["HL_Range_Ratio"] = (feat["High"] - feat["Low"]) / feat["Close"]
    feat["OC_Return"] = (feat["Close"] - feat["Open"]) / feat["Open"]
    
    sma10 = feat["Adj Close"].rolling(window=10, min_periods=1).mean()
    sma30 = feat["Adj Close"].rolling(window=30, min_periods=1).mean()
    feat["Close_to_SMA10"] = (feat["Adj Close"] / sma10) - 1.0
    feat["Close_to_SMA30"] = (feat["Adj Close"] / sma30) - 1.0
    
    # D. Volume features
    vol = feat["Volume"].astype(float)
    # Handle zero volume to prevent division-by-zero infinities
    vol_safe_shift = vol.shift(1).replace(0.0, np.nan)
    vol_pct = (vol - vol.shift(1)) / vol_safe_shift
    feat["Volume_Pct_Change"] = vol_pct.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=-1.0, upper=10.0)
    
    sma_vol20 = vol.rolling(window=20, min_periods=1).mean()
    feat["Volume_to_SMA20"] = (vol / (sma_vol20 + 1e-8)).clip(upper=20.0)
    feat["Log_Volume"] = np.log(vol + 1.0)

    # Strictly causal zero-fill for undefined initial lags/returns (e.g., t=0 for Log_Return, t=0..lag for lags).
    # Backward fill (bfill) is explicitly NOT used to prevent propagating future information into warmup rows.
    # Targets are excluded to preserve terminal NaNs.
    for col in FEATURE_COLUMNS:
        feat[col] = feat[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # Metadata columns
    keep_cols = ["Date", "Ticker"] + FEATURE_COLUMNS + [TARGET_VOLATILITY, TARGET_VARIANCE]
    return feat[keep_cols].copy()


def build_all_features() -> Dict[str, pd.DataFrame]:
    """Build and save feature datasets for all 5 stocks."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    all_features = {}
    
    for ticker in TICKERS:
        proc_file = PROCESSED_DIR / f"{ticker}.csv"
        if not proc_file.exists():
            raise FileNotFoundError(f"Processed file not found: {proc_file}")
            
        df = pd.read_csv(proc_file)
        feat_df = extract_features(df)
        
        out_file = FEATURES_DIR / f"{ticker}_features.csv"
        feat_df.to_csv(out_file, index=False)
        print(f"Generated {len(FEATURE_COLUMNS)} features for {ticker} ({len(feat_df)} rows) -> {out_file}")
        all_features[ticker] = feat_df
        
    return all_features


if __name__ == "__main__":
    build_all_features()
