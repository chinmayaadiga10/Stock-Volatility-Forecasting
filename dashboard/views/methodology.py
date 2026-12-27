"""Methodology view: verified documentation of the actual implemented research pipeline."""

import pandas as pd
import streamlit as st

from components.data_loader import DashboardDataset, get_coverage_summary


def render(dataset: DashboardDataset) -> None:
    """Render the Methodology page grounded strictly in repository source code."""
    coverage = get_coverage_summary(dataset)

    st.markdown(
        """
        <div class="terminal-header">
            <div class="terminal-kicker">Methodology &middot; Implementation Specification</div>
            <h1 class="terminal-title">Methodology</h1>
            <p class="terminal-subtitle">
                Documentation of the actual data pipeline, causal feature engineering, chronological
                splitting, model architectures, training configuration, and evaluation metrics
                implemented in this repository.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## 1. Research Objective & Dataset")
    st.markdown(
        f"""
        This study evaluates out-of-sample **five-day forward realized volatility** forecasting across
        **{coverage['num_stocks']} NSE large-cap equities**: `{', '.join(coverage['tickers'])}`.
        Raw inputs consist of daily OHLCV and Adjusted Close records (`Date`, `Open`, `High`, `Low`,
        `Close`, `Adj Close`, `Volume`). The exported test window spans **{coverage['start_date']} to
        {coverage['end_date']}** (**{coverage['total_observations']:,}** total stock-day observations).
        """
    )

    st.markdown("## 2. Target Variable")
    st.markdown(
        """
        For forecast origin trading day $t$, the forward 5-day target is constructed strictly from future
        daily log returns $r_{t+1}, \\dots, r_{t+5}$:

        - `Target_Forward_RV_5d`: $RV_{t, 5} = \\sum_{k=1}^{5} r_{t+k}^2$
        - `Target_Forward_Volatility_5d`: $\\sigma_{t, 5} = \\sqrt{RV_{t, 5}}$

        This ensures the exact algebraic identity $RV = \\text{Vol}^2$ in decimal units.
        """
    )

    st.markdown("## 3. Feature Engineering (22 Strictly Causal Features)")
    st.markdown(
        """
        Implemented in `src/features.py`. Every input feature uses information available **at or before
        day $t$**. Warmup periods use causal expanding windows (`min_periods=1`) or zero-fill for
        undefined initial lags — never backward fill (`bfill`). Multi-day moving-average ratios use
        `Adj Close` to prevent split discontinuities.
        """
    )
    feat_table = pd.DataFrame(
        [
            ("A. Returns (10)", "Log_Return, Return_Lag_1..5, Abs_Return, Abs_Return_Lag_1, Squared_Return, Squared_Return_Lag_1"),
            ("B. Historical Volatility (5)", "Hist_Vol_5d, Hist_Vol_10d, Hist_Vol_20d, Hist_Vol_30d, Parkinson_Vol_10d"),
            ("C. Price & Range (4)", "HL_Range_Ratio, OC_Return, Close_to_SMA10, Close_to_SMA30"),
            ("D. Volume (3)", "Volume_Pct_Change, Volume_to_SMA20, Log_Volume"),
        ],
        columns=["Feature Group", "Features (Input at day t)"],
    )
    st.dataframe(feat_table, hide_index=True, use_container_width=True)

    st.markdown("## 4. Chronological Splitting & Purge Boundaries")
    st.markdown(
        """
        Implemented in `src/splitter.py` with **30-day lookback sequences** and **2,898 eligible
        forecast origins** per security:
        """
    )
    split_table = pd.DataFrame(
        [
            ("Training", "2,028", "~70%", "Fit model weights and scalers (train-only)"),
            ("Purge Gap 1", "5 days", "Boundary", "Prevents train/validation target overlap"),
            ("Validation", "430", "~15%", "Early stopping, LR scheduling, checkpoint selection"),
            ("Purge Gap 2", "5 days", "Boundary", "Prevents validation/test target overlap"),
            ("Testing", "430", "~15%", "Strict out-of-sample evaluation only"),
        ],
        columns=["Partition", "Origins / Days", "Share", "Role"],
    )
    st.dataframe(split_table, hide_index=True, use_container_width=True)

    st.markdown("## 5. Forecasting Models")
    models_table = pd.DataFrame(
        [
            ("LSTM", "Deep Learning", "src/models/lstm.py", "2-layer LSTM (hidden=64, dropout=0.2) + Linear(64→32) + ReLU + Dropout + Linear(32→1) + Softplus"),
            ("GRU", "Deep Learning", "src/models/gru.py", "2-layer GRU (hidden=64, dropout=0.2) + Linear(64→32) + ReLU + Dropout + Linear(32→1) + Softplus"),
            ("Transformer Encoder", "Deep Learning", "src/models/transformer.py", "Linear proj (22→64) + learnable positional encoding (max_len=30) + 2 Encoder layers (nhead=4, ff=128, GELU, dropout=0.2) + LayerNorm + head + Softplus"),
            ("GARCH(1,1)", "Statistical Baseline", "src/baselines/", "Classical conditional variance benchmark"),
            ("HV-30", "Historical Baseline", "src/baselines/", "30-day rolling historical volatility baseline"),
            ("HV-5", "Historical Baseline", "src/baselines/", "5-day rolling historical volatility baseline"),
        ],
        columns=["Model", "Family", "Source", "Verified Specification"],
    )
    st.dataframe(models_table, hide_index=True, use_container_width=True)

    st.markdown("## 6. Training Configuration")
    st.markdown("Default configuration verified from `TrainingConfig` in `src/training/engine.py`:")
    train_table = pd.DataFrame(
        [
            ("Optimizer", "AdamW (lr=0.001, weight_decay=1e-5)"),
            ("Loss Function", "HuberLoss (delta=1.0)"),
            ("Batch Size / Max Epochs", "32 / 100"),
            ("LR Scheduler", "ReduceLROnPlateau (mode='min', factor=0.5, patience=5, min_lr=1e-6)"),
            ("Gradient Clipping", "Max norm = 1.0 (error_if_nonfinite=True)"),
            ("Early Stopping", "Validation loss, patience=15, min_delta=1e-5"),
            ("Reproducibility", "seed=42, deterministic=True (MPS warn_only where unsupported)"),
            ("Test-Set Isolation", "Test DataLoader discarded immediately in train_experiment()"),
        ],
        columns=["Setting", "Verified Default"],
    )
    st.dataframe(train_table, hide_index=True, use_container_width=True)

    st.markdown("## 7. Evaluation Metrics")
    eval_table = pd.DataFrame(
        [
            ("Vol_MAE", "Volatility (5d)", "Lower is better", "Mean absolute volatility forecast error"),
            ("Vol_RMSE", "Volatility (5d)", "Lower is better", "Root mean squared volatility forecast error"),
            ("RV_MAE", "Variance (5d RV)", "Lower is better", "Mean absolute realized-variance error"),
            ("RV_RMSE", "Variance (5d RV)", "Lower is better", "Root mean squared realized-variance error"),
            ("QLIKE", "Variance (5d RV)", "Lower is better", "Quasi-likelihood variance loss"),
            ("Normalized_QLIKE", "Variance (5d RV)", "Lower is better", "Normalized QLIKE loss"),
            ("Correlation", "Volatility (5d)", "Higher is better", "Pearson correlation between actual and predicted volatility"),
            ("Bias", "Volatility (5d)", "Closer to 0", "Mean residual (Predicted − Actual)"),
            ("Variability_Ratio", "Volatility (5d)", "Closer to 1.0", "Std(Predicted) / Std(Actual)"),
        ],
        columns=["Metric", "Scale", "Direction", "Definition"],
    )
    st.dataframe(eval_table, hide_index=True, use_container_width=True)

    st.markdown("## 8. Validation & Integrity Guarantees")
    st.markdown(
        """
        - **Causal feature verification:** `tests/test_feature_causality.py` verifies future perturbations
          do not affect features at day $t$.
        - **Zero-overlap purge audit:** `src/splitter.py` explicitly asserts that training target end dates
          precede validation target start dates, and validation end dates precede test start dates.
        - **Unit identity audit:** `target_identity_audit.csv` and `model_evaluation_by_stock.csv` track
          `|RV − Vol²|` error for both targets and model predictions.
        - **Atomic artifact promotion:** `src/training/engine.py` stages checkpoints, history CSVs, and
          configs before atomic `os.replace()` promotion with best-effort rollback.
        """
    )

    st.markdown("## 9. Experimental Limitations")
    st.markdown(
        """
        - **Limited universe:** Evaluation covers five large-cap NSE equities; results may not generalize
          to mid-cap, small-cap, or non-Indian markets with different liquidity and microstructure profiles.
        - **Single forecast horizon:** Models target 5-day forward realized volatility exclusively; relative
          rankings may differ at 1-day, 10-day, or 22-day horizons.
        - **Overlapping targets:** Consecutive 5-day forward windows share up to four daily returns,
          introducing expected short-lag serial correlation in residuals and evaluation errors.
        - **Regime sensitivity:** Neural models trained on historical volatility regimes may smooth or
          under-predict abrupt tail-risk spikes during out-of-sample structural shifts.
        - **No online retraining:** Test-set predictions are generated strictly out-of-sample from fixed
          validation-selected checkpoints without rolling parameter updates.
        """
    )
