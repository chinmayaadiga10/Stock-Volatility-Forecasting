"""Baseline forecasting visualization module.

Generates:
1. reports/figures/baseline_forecasts_comparison.png: Actual vs Forecast time-series.
2. reports/figures/baseline_metrics_comparison.png: Grouped bar chart comparing MAE, RMSE, QLIKE.
3. reports/figures/baseline_error_distribution.png: Boxplots of absolute forecast errors.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.features import TICKERS

PREDICTIONS_DIR: Path = PROJECT_ROOT / "data" / "predictions"
FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10


def generate_baseline_plots():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Forecast Comparison Time-Series (5 subplots)
    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)
    
    for i, ticker in enumerate(TICKERS):
        df_hv = pd.read_csv(PREDICTIONS_DIR / f"hv_predictions_{ticker}.csv")
        df_garch = pd.read_csv(PREDICTIONS_DIR / f"garch_predictions_{ticker}.csv")
        
        df_hv["Date"] = pd.to_datetime(df_hv["Date"])
        
        ax = axes[i]
        ax.plot(df_hv["Date"], df_hv["Target_Actual_Vol_5d"], color="#111111", linewidth=1.5, label="Actual Realized Vol (5d)", alpha=0.9)
        ax.plot(df_hv["Date"], df_hv["Pred_HV30_Vol_5d"], color="#1f77b4", linewidth=1.2, linestyle="--", label="Historical Vol (30d)", alpha=0.85)
        ax.plot(df_hv["Date"], df_garch["Pred_GARCH_Vol_5d"], color="#d62728", linewidth=1.2, label="GARCH(1,1)", alpha=0.85)
        
        ax.set_title(f"{ticker} — Out-of-Sample 5-Day Volatility Forecasts (Feb 2025 - Nov 2026)", fontsize=11, fontweight="bold")
        ax.set_ylabel("5-Day Volatility", fontsize=9)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)
        
    axes[-1].set_xlabel("Forecast Origin Date", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "baseline_forecasts_comparison.png", dpi=300)
    plt.close()
    
    # 2. Baseline Metrics Comparison Bar Charts
    metrics_df = pd.read_csv(REPORTS_DIR / "baseline_comparison_results.csv")
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    
    sns.barplot(data=metrics_df, x="Ticker", y="MAE", hue="Model", palette="muted", ax=ax1)
    ax1.set_title("Mean Absolute Error (MAE) [Lower is Better]", fontweight="bold", fontsize=10)
    ax1.set_ylabel("MAE")
    ax1.tick_params(axis="x", rotation=30)
    ax1.legend(fontsize=8)
    
    sns.barplot(data=metrics_df, x="Ticker", y="RMSE", hue="Model", palette="muted", ax=ax2)
    ax2.set_title("Root Mean Squared Error (RMSE) [Lower is Better]", fontweight="bold", fontsize=10)
    ax2.set_ylabel("RMSE")
    ax2.tick_params(axis="x", rotation=30)
    ax2.legend(fontsize=8)
    
    sns.barplot(data=metrics_df, x="Ticker", y="QLIKE_Normalized", hue="Model", palette="muted", ax=ax3)
    ax3.set_title("QLIKE Loss (Variance) [Lower is Better]", fontweight="bold", fontsize=10)
    ax3.set_ylabel("QLIKE (Normalized)")
    ax3.tick_params(axis="x", rotation=30)
    ax3.legend(fontsize=8)
    
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "baseline_metrics_comparison.png", dpi=300)
    plt.close()
    
    print("Baseline visualization figures saved to reports/figures/.")


if __name__ == "__main__":
    generate_baseline_plots()
