"""Model Comparison view: aggregate and cross-stock evaluation across six forecasting approaches."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import MODEL_DISPLAY_NAMES, DashboardDataset
from components.styles import MODEL_COLORS, style_plotly_dark

DEEP_LEARNING_MODELS = ("GRU", "LSTM", "TRANSFORMER")

METRIC_SPECS: Dict[str, Tuple[str, str, str, str, str]] = {
    "QLIKE": (
        "QLIKE",
        "Variance (5d RV)",
        "lower",
        ".4f",
        "Quasi-likelihood variance loss; lower (more negative) indicates better fit.",
    ),
    "Normalized_QLIKE": (
        "Normalized QLIKE",
        "Variance (5d RV)",
        "lower",
        ".4f",
        "Scale-adjusted QLIKE loss relative to actual variance; lower is better.",
    ),
    "Vol_MAE": (
        "Vol MAE",
        "Volatility (5d Vol)",
        "lower",
        ".5f",
        "Mean absolute error on 5-day volatility; lower is better.",
    ),
    "Vol_RMSE": (
        "Vol RMSE",
        "Volatility (5d Vol)",
        "lower",
        ".5f",
        "Root mean squared error on 5-day volatility; lower is better.",
    ),
    "RV_MAE": (
        "RV MAE",
        "Variance (5d RV)",
        "lower",
        ".6f",
        "Mean absolute error on 5-day realized variance; lower is better.",
    ),
    "RV_RMSE": (
        "RV RMSE",
        "Variance (5d RV)",
        "lower",
        ".6f",
        "Root mean squared error on 5-day realized variance; lower is better.",
    ),
    "Correlation": (
        "Correlation",
        "Volatility (5d Vol)",
        "higher",
        ".4f",
        "Pearson correlation between actual and predicted volatility; higher is generally better alongside error metrics.",
    ),
    "Bias": (
        "Bias (Pred − Actual)",
        "Volatility (5d Vol)",
        "zero",
        "+.5f",
        "Mean forecast error; closer to 0 indicates lower systematic bias.",
    ),
    "Variability_Ratio": (
        "Variability Ratio",
        "Volatility (5d Vol)",
        "one",
        ".4f",
        "Ratio of forecast std. dev. to actual std. dev.; closer to 1.0 indicates matched dispersion.",
    ),
}


def _model_label(model_key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_key, model_key)


def _direction_label(direction: str) -> str:
    if direction == "lower":
        return "Lower is better"
    if direction == "higher":
        return "Higher is better"
    if direction == "zero":
        return "Closer to 0 is better"
    if direction == "one":
        return "Closer to 1.0 is better"
    return direction


def rank_models(df: pd.DataFrame, metric_col: str, direction: str) -> pd.Series:
    """Compute metric-specific ranks (1 = best) respecting direction and ties (average rank)."""
    vals = pd.to_numeric(df[metric_col], errors="coerce")
    if direction == "lower":
        score, ascending = vals, True
    elif direction == "higher":
        score, ascending = vals, False
    elif direction == "zero":
        score, ascending = vals.abs(), True
    elif direction == "one":
        score, ascending = (vals - 1.0).abs(), True
    else:
        raise ValueError(f"Unsupported ranking direction: {direction}")
    return score.rank(ascending=ascending, method="average", na_option="keep")


def _sort_for_metric(df: pd.DataFrame, metric_col: str, direction: str) -> pd.DataFrame:
    ranked = df.copy()
    ranked["_rank"] = rank_models(ranked, metric_col, direction)
    return ranked.sort_values(["_rank", "Model"], na_position="last").drop(columns=["_rank"])


def _build_aggregate_table(dataset: DashboardDataset) -> pd.DataFrame:
    return dataset.eval_aggregate.merge(
        dataset.normalized_qlike_aggregate, on="Model", how="left"
    ).copy()


def _build_by_stock_table(dataset: DashboardDataset) -> pd.DataFrame:
    return dataset.eval_by_stock.merge(
        dataset.normalized_qlike_by_stock, on=["Ticker", "Model"], how="left"
    ).copy()


def render(dataset: DashboardDataset) -> None:
    """Render the redesigned Model Comparison page using validated evaluation CSVs."""
    st.markdown(
        """
        <div class="terminal-header">
            <div class="terminal-kicker">Model Comparison &middot; Out-of-Sample Evaluation</div>
            <h1 class="terminal-title">Model Comparison</h1>
            <p class="terminal-subtitle">
                Comparative evaluation of statistical baselines and deep learning approaches
                for five-day realized volatility forecasting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    agg_df = _build_aggregate_table(dataset)
    stock_df = _build_by_stock_table(dataset)
    tickers = sorted(stock_df["Ticker"].unique().tolist())

    c1, c2 = st.columns([1.2, 1.4])
    with c1:
        scope = st.selectbox(
            "Evaluation Scope",
            options=["All Securities (Aggregate)"] + tickers,
            index=0,
        )
    available_metrics = [m for m in METRIC_SPECS if m in agg_df.columns]
    with c2:
        selected_metric = st.selectbox(
            "Primary Metric for Chart & Ranking",
            options=available_metrics,
            index=0,
            format_func=lambda m: f"{METRIC_SPECS[m][0]} ({_direction_label(METRIC_SPECS[m][2])})",
        )

    is_aggregate = scope == "All Securities (Aggregate)"
    active_df = agg_df.copy() if is_aggregate else stock_df[stock_df["Ticker"] == scope].copy()
    if active_df.empty:
        st.warning("No evaluation data available for the selected scope.")
        return

    label, scale, direction, fmt, desc = METRIC_SPECS[selected_metric]
    active_sorted = _sort_for_metric(active_df, selected_metric, direction)

    # --- Evaluation Table ---
    scope_heading = "Aggregate Out-of-Sample Performance" if is_aggregate else f"Out-of-Sample Performance: {scope}"
    st.markdown(f"## {scope_heading}")
    st.caption(f"Selected metric: **{label}** — {scale}. {_direction_label(direction)}. {desc}")

    display_cols = [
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
    display_cols = [c for c in display_cols if c in active_sorted.columns]
    display_table = active_sorted[display_cols].copy()
    display_table["Model"] = display_table["Model"].map(_model_label)
    display_table.insert(1, "Metric_Rank", rank_models(active_sorted, selected_metric, direction))

    st.dataframe(
        display_table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "Metric_Rank": st.column_config.NumberColumn(f"{label} Rank", format="%.1f"),
            "QLIKE": st.column_config.NumberColumn("QLIKE (RV)", format="%.4f"),
            "Normalized_QLIKE": st.column_config.NumberColumn("Norm. QLIKE (RV)", format="%.4f"),
            "QLIKE_Rank": st.column_config.NumberColumn("QLIKE Rank", format="%.2f"),
            "Vol_MAE": st.column_config.NumberColumn("Vol MAE", format="%.5f"),
            "Vol_RMSE": st.column_config.NumberColumn("Vol RMSE", format="%.5f"),
            "RV_MAE": st.column_config.NumberColumn("RV MAE", format="%.6f"),
            "RV_RMSE": st.column_config.NumberColumn("RV RMSE", format="%.6f"),
            "Correlation": st.column_config.NumberColumn("Corr. (Vol)", format="%.4f"),
            "Variability_Ratio": st.column_config.NumberColumn("Var. Ratio", format="%.4f"),
            "Bias": st.column_config.NumberColumn("Bias (Vol)", format="%+.5f"),
        },
    )

    # --- Independently Scaled QLIKE & Normalized QLIKE Charts ---
    st.markdown("## Variance-Scale Loss Comparison (Independently Scaled)")
    q_col1, q_col2 = st.columns(2)

    with q_col1:
        qlike_df = _sort_for_metric(active_df, "QLIKE", "lower")
        fig_q = go.Figure(
            go.Bar(
                x=qlike_df["Model"].map(_model_label),
                y=qlike_df["QLIKE"],
                marker_color=[MODEL_COLORS.get(m, "#6B9EC2") for m in qlike_df["Model"]],
                text=[f"{v:.4f}" for v in qlike_df["QLIKE"]],
                textposition="outside",
                textfont=dict(size=11),
                hovertemplate="%{x}<br>QLIKE: %{y:.4f}<extra></extra>",
            )
        )
        style_plotly_dark(
            fig_q,
            yaxis_title="QLIKE (Variance Scale)",
            height=330,
            title=f"{'Aggregate' if is_aggregate else scope} QLIKE (More Negative = Better)",
        )
        fig_q.update_layout(showlegend=False, xaxis=dict(showgrid=False))
        st.plotly_chart(fig_q, use_container_width=True)

    with q_col2:
        if "Normalized_QLIKE" in active_df.columns:
            norm_df = _sort_for_metric(active_df, "Normalized_QLIKE", "lower")
            fig_nq = go.Figure(
                go.Bar(
                    x=norm_df["Model"].map(_model_label),
                    y=norm_df["Normalized_QLIKE"],
                    marker_color=[MODEL_COLORS.get(m, "#6B9EC2") for m in norm_df["Model"]],
                    text=[f"{v:.4f}" for v in norm_df["Normalized_QLIKE"]],
                    textposition="outside",
                    textfont=dict(size=11),
                    hovertemplate="%{x}<br>Norm. QLIKE: %{y:.4f}<extra></extra>",
                )
            )
            style_plotly_dark(
                fig_nq,
                yaxis_title="Normalized QLIKE",
                height=330,
                title=f"{'Aggregate' if is_aggregate else scope} Normalized QLIKE (Lower = Better)",
            )
            fig_nq.update_layout(showlegend=False, xaxis=dict(showgrid=False))
            st.plotly_chart(fig_nq, use_container_width=True)

    # --- Selected Primary Metric Chart ---
    st.markdown(f"## Selected Metric: {label}")
    bar_df = active_sorted.copy()
    fig_bar = go.Figure(
        go.Bar(
            x=bar_df["Model"].map(_model_label),
            y=bar_df[selected_metric],
            marker_color=[MODEL_COLORS.get(m, "#6B9EC2") for m in bar_df["Model"]],
            text=[f"{v:{fmt}}" if pd.notna(v) else "N/A" for v in bar_df[selected_metric]],
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="%{x}<br>" + f"{label}: %{{y:{fmt}}}<extra></extra>",
        )
    )
    style_plotly_dark(
        fig_bar,
        yaxis_title=label,
        height=320,
        title=f"{label} — {'Aggregate' if is_aggregate else scope} ({_direction_label(direction)})",
    )
    fig_bar.update_layout(showlegend=False, xaxis=dict(showgrid=False))
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- Cross-Security Heatmap ---
    st.markdown("## Cross-Security Performance Heatmap")
    st.caption(
        f"Metric: **{label}** ({scale}; {_direction_label(direction)}). "
        "Each cell displays the exact evaluation value from the per-stock CSVs."
    )
    pivot_df = stock_df.pivot(index="Model", columns="Ticker", values=selected_metric)
    model_order = _sort_for_metric(agg_df, selected_metric, direction)["Model"].tolist()
    pivot_df = pivot_df.reindex([m for m in model_order if m in pivot_df.index])

    if direction == "lower":
        colorscale, z_vals = "Teal_r", pivot_df.to_numpy(dtype=float)
    elif direction == "higher":
        colorscale, z_vals = "Teal", pivot_df.to_numpy(dtype=float)
    elif direction == "zero":
        colorscale, z_vals = "Teal_r", np.abs(pivot_df.to_numpy(dtype=float))
    else:
        colorscale, z_vals = "Teal_r", np.abs(pivot_df.to_numpy(dtype=float) - 1.0)

    text_vals = [
        [f"{val:{fmt}}" if pd.notna(val) else "N/A" for val in row]
        for row in pivot_df.to_numpy(dtype=float)
    ]
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(pivot_df.columns),
            y=[_model_label(m) for m in pivot_df.index],
            text=text_vals,
            texttemplate="%{text}",
            colorscale=colorscale,
            showscale=True,
            hovertemplate="Model: %{y}<br>Security: %{x}<br>Value: %{text}<extra></extra>",
        )
    )
    style_plotly_dark(fig_hm, height=320)
    fig_hm.update_layout(yaxis=dict(autorange="reversed", showgrid=False), xaxis=dict(showgrid=False))
    st.plotly_chart(fig_hm, use_container_width=True)

    # --- Metric-Specific Rankings Summary ---
    st.markdown("## Metric-Specific Rankings (Aggregate)")
    st.caption(
        "Rank 1 denotes the best value for each metric individually. Ties receive average ranks. "
        "Bias is ranked by |Bias| closeness to 0; Variability Ratio is ranked by |VR − 1.0| closeness to 1.0."
    )
    rank_table = pd.DataFrame({"Model": agg_df["Model"].map(_model_label)})
    for m_key in ("QLIKE", "Normalized_QLIKE", "Vol_MAE", "Vol_RMSE", "Correlation", "Bias", "Variability_Ratio"):
        if m_key in agg_df.columns:
            rank_table[METRIC_SPECS[m_key][0]] = rank_models(
                agg_df, m_key, METRIC_SPECS[m_key][2]
            )
    rank_table = rank_table.sort_values("QLIKE").reset_index(drop=True)
    st.dataframe(rank_table, hide_index=True, use_container_width=True)

    # --- Research Interpretation ---
    st.markdown("## Key Comparative Findings")
    best_qlike = _sort_for_metric(agg_df, "QLIKE", "lower").iloc[0]
    best_vol_mae = _sort_for_metric(agg_df, "Vol_MAE", "lower").iloc[0]
    best_vol_rmse = _sort_for_metric(agg_df, "Vol_RMSE", "lower").iloc[0]
    best_corr = _sort_for_metric(agg_df, "Correlation", "higher").iloc[0]
    best_bias = _sort_for_metric(agg_df, "Bias", "zero").iloc[0]
    best_dl_q = _sort_for_metric(
        agg_df[agg_df["Model"].isin(DEEP_LEARNING_MODELS)], "QLIKE", "lower"
    ).iloc[0]

    dl_beats_qlike = best_dl_q["Model"] == best_qlike["Model"]
    qlike_winners_by_stock = (
        stock_df.sort_values("QLIKE").groupby("Ticker", as_index=False).first()
    )
    winner_counts = qlike_winners_by_stock["Model"].value_counts().to_dict()
    winner_summary = ", ".join(
        f"{_model_label(k)} ({v}/5)" for k, v in winner_counts.items()
    )

    findings_text = (
        f"- **QLIKE (variance loss):** {_model_label(best_qlike['Model'])} leads in aggregate "
        f"({best_qlike['QLIKE']:.4f}). Across individual securities, the lowest QLIKE is achieved by: "
        f"{winner_summary}.\n"
        f"- **Volatility error & correlation trade-offs:** {_model_label(best_vol_mae['Model'])} achieves "
        f"the lowest Vol MAE ({best_vol_mae['Vol_MAE']:.5f}), {_model_label(best_vol_rmse['Model'])} "
        f"achieves the lowest Vol RMSE ({best_vol_rmse['Vol_RMSE']:.5f}), and "
        f"{_model_label(best_corr['Model'])} records the highest mean correlation "
        f"({best_corr['Correlation']:.4f}). {_model_label(best_bias['Model'])} has the smallest "
        f"absolute bias ({best_bias['Bias']:+.5f}).\n"
        f"- **Deep learning vs. statistical baselines:** "
        + (
            f"{_model_label(best_dl_q['Model'])} outperforms all baselines on aggregate QLIKE."
            if dl_beats_qlike
            else f"Deep learning models do **not** outperform classical baselines on aggregate QLIKE "
                 f"(best neural model: {_model_label(best_dl_q['Model'])} at {best_dl_q['QLIKE']:.4f} vs. "
                 f"{_model_label(best_qlike['Model'])} at {best_qlike['QLIKE']:.4f}), reflecting "
                 f"under-prediction bias and lower forecast dispersion."
        )
    )
    st.markdown(f'<div class="findings-box">{findings_text}</div>', unsafe_allow_html=True)
