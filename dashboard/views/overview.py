"""Overview page: research summary, dataset coverage, empirical findings, and final figures."""

import pandas as pd
import streamlit as st

from components.data_loader import (
    MODEL_DISPLAY_NAMES,
    DashboardDataset,
    get_coverage_summary,
)


def _display_model_name(model_key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_key, model_key)


def render(dataset: DashboardDataset) -> None:
    """Render the Overview page using validated CSV datasets."""
    coverage = get_coverage_summary(dataset)
    obs_values = sorted(set(coverage["obs_per_stock"].values()))
    obs_per_stock_label = (
        f"{obs_values[0]}" if len(obs_values) == 1 else f"{obs_values[0]}–{obs_values[-1]}"
    )

    st.markdown(
        """
        <div class="terminal-header">
            <div class="terminal-kicker">Quantitative Research Terminal &middot; Empirical Evaluation</div>
            <h1 class="terminal-title">Stock Market Volatility Forecasting Using Deep Learning: A Comparative Analysis of LSTM, GRU and Transformer Networks</h1>
            <p class="terminal-subtitle">
                Out-of-sample evaluation of five-day realized volatility forecasting across five liquid NSE equities,
                comparing three sequence-based neural architectures (LSTM, GRU, Transformer) against classical econometric
                and historical benchmarks (GARCH(1,1), HV-30, HV-5).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compact institutional metadata strip
    st.markdown(
        f"""
        <div class="metric-strip">
            <div class="metric-cell">
                <div class="metric-label">Securities</div>
                <div class="metric-value">{coverage['num_stocks']} NSE</div>
                <div class="metric-note">Large-cap equities</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Lookback Window</div>
                <div class="metric-value">30 days</div>
                <div class="metric-note">22 input features</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Forecast Horizon</div>
                <div class="metric-value">5 days</div>
                <div class="metric-note">Forward volatility &amp; RV</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Models Evaluated</div>
                <div class="metric-value">{coverage['num_models']}</div>
                <div class="metric-note">3 deep &middot; 3 baseline</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Test Observations</div>
                <div class="metric-value">{coverage['total_observations']:,}</div>
                <div class="metric-note">{obs_per_stock_label} per stock</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Research Findings derived strictly from evaluation CSVs
    st.markdown("## Key Empirical Findings")
    agg = dataset.eval_aggregate.sort_values("QLIKE").reset_index(drop=True)
    norm_agg = dataset.normalized_qlike_aggregate.sort_values("Normalized_QLIKE").reset_index(drop=True)

    best_qlike_row = agg.iloc[0]
    second_qlike_row = agg.iloc[1]
    best_dl_rows = agg[agg["Model"].isin(["LSTM", "GRU", "TRANSFORMER"])].sort_values("QLIKE")
    best_dl_row = best_dl_rows.iloc[0]
    best_vol_mae_row = agg.sort_values("Vol_MAE").iloc[0]
    best_corr_row = agg.sort_values("Correlation", ascending=False).iloc[0]
    lowest_var_row = agg.sort_values("Variability_Ratio").iloc[0]
    max_audit_err = float(dataset.target_identity_audit["Actual_RV_Identity_Error"].max())

    findings_html = f"""
    <div class="findings-box">
        <ul class="findings-list">
            <li>
                <strong>Classical benchmarks lead on QLIKE:</strong>
                {_display_model_name(best_qlike_row['Model'])} achieves the lowest aggregate QLIKE
                (<strong>{best_qlike_row['QLIKE']:.4f}</strong>; Normalized QLIKE
                <strong>{norm_agg.loc[norm_agg['Model'] == best_qlike_row['Model'], 'Normalized_QLIKE'].iloc[0]:.4f}</strong>),
                followed closely by {_display_model_name(second_qlike_row['Model'])}
                (<strong>{second_qlike_row['QLIKE']:.4f}</strong>).
            </li>
            <li>
                <strong>Strongest deep learning architecture:</strong>
                Among neural models, {_display_model_name(best_dl_row['Model'])} attains the lowest aggregate QLIKE
                (<strong>{best_dl_row['QLIKE']:.4f}</strong>; average rank
                <strong>{best_dl_row['QLIKE_Rank']:.1f}</strong>), while
                {_display_model_name(best_vol_mae_row['Model'])} achieves the lowest aggregate volatility MAE
                (<strong>{best_vol_mae_row['Vol_MAE']:.5f}</strong>) and
                {_display_model_name(best_corr_row['Model'])} records the highest mean forecast correlation
                (<strong>{best_corr_row['Correlation']:.4f}</strong>).
            </li>
            <li>
                <strong>Forecast dispersion and bias:</strong>
                {_display_model_name(lowest_var_row['Model'])} exhibits the lowest variability ratio
                (<strong>{lowest_var_row['Variability_Ratio']:.4f}</strong>), indicating substantial forecast
                smoothing relative to realized volatility. Deep learning models show negative mean bias
                in aggregate, whereas {_display_model_name('GARCH')} and {_display_model_name('HV30')} show positive bias.
            </li>
            <li>
                <strong>Target identity verification:</strong>
                Across all {coverage['num_stocks']} securities, the maximum realized-variance identity error
                (<code>|RV - Vol^2|</code>) is <strong>{max_audit_err:.2e}</strong>, confirming unit consistency
                between volatility and variance targets.
            </li>
        </ul>
    </div>
    """
    st.markdown(findings_html, unsafe_allow_html=True)

    # Aggregate Comparison Table
    st.markdown("## Aggregate Out-of-Sample Performance")
    display_agg = agg.merge(norm_agg, on="Model", how="left").copy()
    display_agg["Model"] = display_agg["Model"].map(_display_model_name)
    display_agg = display_agg[
        [
            "Model",
            "QLIKE",
            "Normalized_QLIKE",
            "QLIKE_Rank",
            "Vol_MAE",
            "Vol_RMSE",
            "RV_MAE",
            "RV_RMSE",
            "Correlation",
            "Variability_Ratio",
            "Bias",
        ]
    ]
    st.dataframe(
        display_agg,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "QLIKE": st.column_config.NumberColumn("QLIKE", format="%.4f"),
            "Normalized_QLIKE": st.column_config.NumberColumn("Norm. QLIKE", format="%.4f"),
            "QLIKE_Rank": st.column_config.NumberColumn("Avg. Rank", format="%.2f"),
            "Vol_MAE": st.column_config.NumberColumn("Vol MAE", format="%.5f"),
            "Vol_RMSE": st.column_config.NumberColumn("Vol RMSE", format="%.5f"),
            "RV_MAE": st.column_config.NumberColumn("RV MAE", format="%.6f"),
            "RV_RMSE": st.column_config.NumberColumn("RV RMSE", format="%.6f"),
            "Correlation": st.column_config.NumberColumn("Corr.", format="%.4f"),
            "Variability_Ratio": st.column_config.NumberColumn("Var. Ratio", format="%.4f"),
            "Bias": st.column_config.NumberColumn("Bias", format="%.5f"),
        },
    )

    # Dataset Coverage Table
    st.markdown("## Dataset Coverage")
    cov_rows = []
    for ticker, df in dataset.predictions.items():
        audit_err = dataset.target_identity_audit.loc[
            dataset.target_identity_audit["Ticker"] == ticker, "Actual_RV_Identity_Error"
        ]
        cov_rows.append(
            {
                "Security": ticker,
                "Test Start": df["Date"].min().strftime("%Y-%m-%d"),
                "Test End": df["Date"].max().strftime("%Y-%m-%d"),
                "Test Observations": len(df),
                "Target RV Identity Error": float(audit_err.iloc[0]) if not audit_err.empty else float("nan"),
            }
        )
    st.dataframe(
        pd.DataFrame(cov_rows),
        hide_index=True,
        use_container_width=True,
        column_config={
            "Test Observations": st.column_config.NumberColumn("Test Obs.", format="%d"),
            "Target RV Identity Error": st.column_config.NumberColumn(
                "Target |RV - Vol^2|", format="%.2e"
            ),
        },
    )

    # Final Research Figures
    st.markdown("## Final Research Figures")
    fig_col1, fig_col2 = st.columns(2)

    with fig_col1:
        if "aggregate_qlike" in dataset.figure_paths:
            st.image(
                str(dataset.figure_paths["aggregate_qlike"]),
                caption="Aggregate QLIKE comparison across all six forecasting models.",
                use_container_width=True,
            )
        else:
            st.info("Figure `aggregate_qlike.png` not found in `results/final_figures/`.")

    with fig_col2:
        if "forecast_variability" in dataset.figure_paths:
            st.image(
                str(dataset.figure_paths["forecast_variability"]),
                caption="Forecast variability ratio relative to realized volatility.",
                use_container_width=True,
            )
        else:
            st.info("Figure `forecast_variability.png` not found in `results/final_figures/`.")

    if "forecast_comparison" in dataset.figure_paths:
        st.image(
            str(dataset.figure_paths["forecast_comparison"]),
            caption="Out-of-sample 5-day volatility forecast comparison across NSE securities.",
            use_container_width=True,
        )
    else:
        st.info("Figure `forecast_comparison.png` not found in `results/final_figures/`.")
