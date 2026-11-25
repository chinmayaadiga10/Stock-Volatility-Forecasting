"""GARCH(1,1) baseline forecasting model for 5-day forward realized volatility.

Methodology:
1. Daily Return Formulation:
   r_t = ln(AdjClose_t / AdjClose_{t-1})
   Scaled to percentage units for numerical optimization stability in arch package:
   R_t = 100 * r_t

2. Econometric Specification:
   Mean Equation: R_t = epsilon_t (Zero mean specification)
   Variance Equation: sigma_t^2 = omega + alpha * epsilon_{t-1}^2 + beta * sigma_{t-1}^2
   where omega > 0, alpha >= 0, beta >= 0, and alpha + beta < 1.

3. Expanding-Window Walk-Forward Forecasting:
   For each test forecast origin t (430 out-of-sample trading days):
   - Only historical returns up to date t are supplied to the estimator (strictly zero future leakage).
   - The model generates 5 analytical step-ahead conditional variance forecasts:
     h_{t+1|t}, h_{t+2|t}, h_{t+3|t}, h_{t+4|t}, h_{t+5|t}
   - Aggregate 5-day forecast variance (in %^2):
     RV_hat_pct_{t, t+5} = sum_{k=1}^5 h_{t+k|t}
   - Scale back to decimal variance:
     RV_hat_dec_{t, t+5} = RV_hat_pct_{t, t+5} / 10,000.0
   - 5-day forecast realized volatility (decimal):
     sigma_hat_dec_{t, t+5} = sqrt(RV_hat_dec_{t, t+5})

4. Evaluation:
   Evaluated on the exact 430 test observations using MAE, RMSE, and QLIKE loss.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Avoid font cache rebuild in restricted environments
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

from arch import arch_model
import numpy as np
import pandas as pd

from src.evaluation import evaluate_forecasts
from src.features import TICKERS

FEATURES_DIR: Path = PROJECT_ROOT / "data" / "features"
SEQUENCES_DIR: Path = PROJECT_ROOT / "data" / "sequences"
PREDICTIONS_DIR: Path = PROJECT_ROOT / "data" / "predictions"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"


def run_garch_baseline(ticker: str, refit_interval: int = 1) -> Tuple[pd.DataFrame, Dict]:
    """Execute walk-forward GARCH(1,1) multi-step forecasts over the test partition.
    
    Parameters:
    -----------
    ticker : str
        Stock symbol (e.g. 'RELIANCE.NS')
    refit_interval : int
        Number of days between model re-estimation (1 = full daily expanding refit).
    """
    print(f"Running GARCH(1,1) walk-forward forecast for {ticker} (430 test steps)...")
    
    # Load test sequences and targets
    npz_file = SEQUENCES_DIR / f"{ticker}_sequences.npz"
    seq = np.load(npz_file, allow_pickle=True)
    y_test = seq["y_test"]        # target 5-day forward realized volatility
    rv_test = seq["rv_test"]      # target 5-day forward realized variance
    dates_test = seq["dates_test"]
    n_test = len(dates_test)
    
    # Load full feature dataset to get entire historical return series
    feat_file = FEATURES_DIR / f"{ticker}_features.csv"
    feat_df = pd.read_csv(feat_file)
    feat_df["Date"] = pd.to_datetime(feat_df["Date"]).dt.strftime("%Y-%m-%d")
    
    # Find index of test start
    test_start_date = dates_test[0]
    test_start_idx = feat_df[feat_df["Date"] == test_start_date].index[0]
    
    # Prepare percentage returns series
    returns_pct = feat_df["Log_Return"].values * 100.0
    
    pred_vol_list = []
    pred_var_list = []
    
    fitted_res = None
    for i in range(n_test):
        origin_idx = test_start_idx + i
        # Historical returns up to origin date (inclusive of day t, exclusive of future days)
        hist_returns = returns_pct[: origin_idx + 1]
        
        # Fit model
        if i % refit_interval == 0 or fitted_res is None:
            model = arch_model(hist_returns, p=1, q=1, mean="Zero", vol="Garch", dist="Normal")
            fitted_res = model.fit(disp="off")
            
        # Forecast 5 steps ahead from origin date
        forecast = fitted_res.forecast(horizon=5)
        # 5 step ahead conditional variances (in %^2)
        step_variances_pct = forecast.variance.iloc[-1].values
        fwd_var_pct = float(np.sum(step_variances_pct))
        
        # Convert %^2 back to decimal variance and volatility
        fwd_var_dec = fwd_var_pct / 10000.0
        fwd_vol_dec = float(np.sqrt(fwd_var_dec))
        
        pred_var_list.append(fwd_var_dec)
        pred_vol_list.append(fwd_vol_dec)
        
        if (i + 1) % 100 == 0 or (i + 1) == n_test:
            print(f"  Step {i + 1}/{n_test} completed for {ticker}")
            
    pred_vol_arr = np.array(pred_vol_list, dtype=np.float64)
    pred_var_arr = np.array(pred_var_list, dtype=np.float64)
    
    # Evaluation
    metrics = evaluate_forecasts(
        y_true_vol=y_test,
        y_pred_vol=pred_vol_arr,
        rv_true=rv_test,
        rv_pred=pred_var_arr,
        model_name="GARCH(1,1)",
        ticker=ticker
    )
    
    # Save predictions
    pred_df = pd.DataFrame({
        "Date": dates_test,
        "Ticker": ticker,
        "Target_Actual_Vol_5d": y_test,
        "Target_Actual_RV_5d": rv_test,
        "Pred_GARCH_Vol_5d": pred_vol_arr,
        "Pred_GARCH_RV_5d": pred_var_arr,
    })
    
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = PREDICTIONS_DIR / f"garch_predictions_{ticker}.csv"
    pred_df.to_csv(pred_path, index=False)
    
    return pred_df, metrics


def evaluate_all_garch(refit_interval: int = 1) -> pd.DataFrame:
    """Run GARCH(1,1) baselines across all 5 tickers."""
    all_results = []
    for ticker in TICKERS:
        _, metrics = run_garch_baseline(ticker, refit_interval=refit_interval)
        all_results.append(metrics)
        print(f"[{ticker}] GARCH(1,1): MAE={metrics['MAE']:.5f}, RMSE={metrics['RMSE']:.5f}, QLIKE={metrics['QLIKE_Normalized']:.4f}")
        
    df_results = pd.DataFrame(all_results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(REPORTS_DIR / "baseline_garch_results.csv", index=False)
    return df_results


if __name__ == "__main__":
    evaluate_all_garch(refit_interval=1)
