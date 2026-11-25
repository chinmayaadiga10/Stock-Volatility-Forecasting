"""Historical Volatility (HV) baseline model for 5-day forward realized volatility.

Methodology:
At forecast origin t, historical daily log returns r_{t-j} (for j = 0, ..., W-1) are observed.
Under the random-walk / martingale benchmark assumption, expected daily variance over the
next 5 trading days equals historical average daily variance:

1. HV-30 (Primary Benchmark - matches 30-day deep learning lookback window):
   Daily Variance: sigma_daily^2 = (1 / 30) * sum_{j=0}^{29} r_{t-j}^2
   5-day Forecast Variance: RV_hat_{t, t+5} = 5 * sigma_daily^2 = (5 / 30) * sum_{j=0}^{29} r_{t-j}^2
   5-day Forecast Volatility: sigma_hat_{t, t+5} = sqrt( RV_hat_{t, t+5} ) = sqrt(5 / 30) * Hist_Vol_30d_t

2. HV-5 (Alternative Benchmark - 5-day persistence):
   5-day Forecast Variance: RV_hat_{t, t+5} = sum_{j=0}^4 r_{t-j}^2
   5-day Forecast Volatility: sigma_hat_{t, t+5} = sqrt( RV_hat_{t, t+5} ) = Hist_Vol_5d_t

Strict Causality:
Exclusively uses returns available at or before day t.
Evaluated on the exact 430 test sequences for each stock.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.evaluation import evaluate_forecasts
from src.features import TICKERS

FEATURES_DIR: Path = PROJECT_ROOT / "data" / "features"
SEQUENCES_DIR: Path = PROJECT_ROOT / "data" / "sequences"
PREDICTIONS_DIR: Path = PROJECT_ROOT / "data" / "predictions"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"


def run_historical_volatility(ticker: str) -> Tuple[pd.DataFrame, List[Dict]]:
    """Generate and evaluate HV-30 and HV-5 baseline forecasts on test partition."""
    # Load test sequence data
    npz_file = SEQUENCES_DIR / f"{ticker}_sequences.npz"
    if not npz_file.exists():
        raise FileNotFoundError(f"Sequence archive not found: {npz_file}")
        
    seq = np.load(npz_file, allow_pickle=True)
    y_test = seq["y_test"]        # target 5-day realized volatility
    rv_test = seq["rv_test"]      # target 5-day realized variance
    dates_test = seq["dates_test"]
    
    # Load feature dataset to retrieve exact unscaled backward rolling features
    feat_file = FEATURES_DIR / f"{ticker}_features.csv"
    feat_df = pd.read_csv(feat_file)
    feat_df["Date"] = pd.to_datetime(feat_df["Date"]).dt.strftime("%Y-%m-%d")
    feat_indexed = feat_df.set_index("Date")
    
    # Extract test rows
    test_rows = feat_indexed.loc[dates_test]
    
    # 1. HV-30 Forecasts:
    # 5-day forecast variance = (5 / 30) * sum_{j=0}^{29} r_{t-j}^2
    # Since Hist_Vol_30d = sqrt(sum_{j=0}^{29} r_{t-j}^2), Hist_Vol_30d^2 = sum r^2
    sum_r2_30d = test_rows["Hist_Vol_30d"].values ** 2
    fwd_var_hv30 = (5.0 / 30.0) * sum_r2_30d
    fwd_vol_hv30 = np.sqrt(fwd_var_hv30)
    
    # 2. HV-5 Forecasts:
    sum_r2_5d = test_rows["Hist_Vol_5d"].values ** 2
    fwd_var_hv5 = sum_r2_5d
    fwd_vol_hv5 = np.sqrt(fwd_var_hv5)
    
    # Evaluate
    res_hv30 = evaluate_forecasts(
        y_true_vol=y_test,
        y_pred_vol=fwd_vol_hv30,
        rv_true=rv_test,
        rv_pred=fwd_var_hv30,
        model_name="Historical_Volatility_30d",
        ticker=ticker
    )
    
    res_hv5 = evaluate_forecasts(
        y_true_vol=y_test,
        y_pred_vol=fwd_vol_hv5,
        rv_true=rv_test,
        rv_pred=fwd_var_hv5,
        model_name="Historical_Volatility_5d",
        ticker=ticker
    )
    
    # Save predictions dataframe
    pred_df = pd.DataFrame({
        "Date": dates_test,
        "Ticker": ticker,
        "Target_Actual_Vol_5d": y_test,
        "Target_Actual_RV_5d": rv_test,
        "Pred_HV30_Vol_5d": fwd_vol_hv30,
        "Pred_HV30_RV_5d": fwd_var_hv30,
        "Pred_HV5_Vol_5d": fwd_vol_hv5,
        "Pred_HV5_RV_5d": fwd_var_hv5,
    })
    
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = PREDICTIONS_DIR / f"hv_predictions_{ticker}.csv"
    pred_df.to_csv(pred_path, index=False)
    
    return pred_df, [res_hv30, res_hv5]


def evaluate_all_hv() -> pd.DataFrame:
    """Run Historical Volatility baselines across all 5 tickers."""
    all_results = []
    for ticker in TICKERS:
        _, metrics_list = run_historical_volatility(ticker)
        all_results.extend(metrics_list)
        for m in metrics_list:
            print(f"[{ticker}] {m['Model']}: MAE={m['MAE']:.5f}, RMSE={m['RMSE']:.5f}, QLIKE={m['QLIKE_Normalized']:.4f}")
            
    df_results = pd.DataFrame(all_results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(REPORTS_DIR / "baseline_hv_results.csv", index=False)
    return df_results


if __name__ == "__main__":
    evaluate_all_hv()
