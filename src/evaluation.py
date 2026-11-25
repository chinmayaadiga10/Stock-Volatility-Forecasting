"""Evaluation metrics framework for volatility forecasting.

Metrics:
1. MAE (Mean Absolute Error):
   MAE = (1 / N) * sum_{i=1}^N | sigma_hat_i - sigma_i |

2. RMSE (Root Mean Squared Error):
   RMSE = sqrt( (1 / N) * sum_{i=1}^N (sigma_hat_i - sigma_i)^2 )

3. QLIKE (Quasi-Likelihood Loss on variance):
   Standard normalized loss:
   QLIKE = (1 / N) * sum_{i=1}^N [ (RV_i / RV_hat_i) - ln(RV_i / RV_hat_i) - 1 ]
   This normalized version satisfies QLIKE >= 0 with QLIKE = 0 if and only if RV_hat == RV.
   
   Also computes the Patton (2011) canonical form:
   QLIKE_canonical = (1 / N) * sum_{i=1}^N [ ln(RV_hat_i) + (RV_i / RV_hat_i) ]

Robust numerical clipping:
Prevents non-positive variance values by enforcing variance >= epsilon (1e-8).
"""

from typing import Dict, Union
import numpy as np
import pandas as pd


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Error (MAE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_pred - y_true)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Squared Error (RMSE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def qlike_loss(
    rv_true: np.ndarray,
    rv_pred: np.ndarray,
    eps: float = 1e-8,
    canonical: bool = False
) -> float:
    """Calculate Quasi-Likelihood (QLIKE) loss on realized and forecasted variance.
    
    Parameters:
    -----------
    rv_true : array-like
        True realized variance (e.g. Target_Forward_RV_5d)
    rv_pred : array-like
        Forecasted variance (e.g. Target_Forward_RV_5d_forecast)
    eps : float
        Small positive constant to avoid division by zero or log(0)
    canonical : bool
        If True, returns Patton (2011) form: mean(ln(rv_pred) + rv_true / rv_pred)
        If False, returns normalized non-negative form: mean(rv_true / rv_pred - ln(rv_true / rv_pred) - 1)
    """
    rv_true = np.asarray(rv_true, dtype=np.float64)
    rv_pred = np.asarray(rv_pred, dtype=np.float64)
    
    # Clip to avoid non-positive variance
    h = np.clip(rv_true, eps, None)
    h_hat = np.clip(rv_pred, eps, None)
    
    ratio = h / h_hat
    if canonical:
        loss = np.log(h_hat) + ratio
    else:
        loss = ratio - np.log(ratio) - 1.0
        
    return float(np.mean(loss))


def evaluate_forecasts(
    y_true_vol: np.ndarray,
    y_pred_vol: np.ndarray,
    rv_true: np.ndarray = None,
    rv_pred: np.ndarray = None,
    model_name: str = "Model",
    ticker: str = "TICKER"
) -> Dict[str, Union[str, float]]:
    """Compute comprehensive evaluation metrics for volatility forecasts."""
    mae = mean_absolute_error(y_true_vol, y_pred_vol)
    rmse = root_mean_squared_error(y_true_vol, y_pred_vol)
    
    # If variance is not explicitly provided, derive as vol^2
    if rv_true is None:
        rv_true = np.asarray(y_true_vol, dtype=np.float64) ** 2
    if rv_pred is None:
        rv_pred = np.asarray(y_pred_vol, dtype=np.float64) ** 2
        
    qlike_norm = qlike_loss(rv_true, rv_pred, canonical=False)
    qlike_canon = qlike_loss(rv_true, rv_pred, canonical=True)
    
    return {
        "Ticker": ticker,
        "Model": model_name,
        "Samples": len(y_true_vol),
        "MAE": mae,
        "RMSE": rmse,
        "QLIKE_Normalized": qlike_norm,
        "QLIKE_Canonical": qlike_canon,
    }
