"""Model Comparison view: aggregate and cross-stock evaluation across six forecasting approaches."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import MODEL_DISPLAY_NAMES, DashboardDataset

DEEP_LEARNING_MODELS = ("GRU", "LSTM", "TRANSFORMER")

# (column_name, display_label, scale, direction, fmt, description)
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
        score = vals
        ascending = True
    elif direction == "higher":
        score = vals
        ascending = False
    elif direction == "zero":
        score = vals.abs()
        ascending = True
    elif direction == "one":
        score = (vals - 1.0).abs()
        ascending = True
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


def _apply_plotly_style(fig: go.Figure, height: int = 340, yaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=34, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor="rgba(128,128,128,0.18)",
            zeroline=True,
            zerolinecolor="rgba(128,128,128,0.35)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=12),
        ),
    )
    return fig


def render(dataset: DashboardDataset) -> None:
    """Render the Model Comparison page using validated evaluation CSVs."""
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

    # --- Controls ---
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

    # --- Primary Metric Bar Chart & QLIKE Comparison ---
    st.markdown("## Performance Visualizations")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        bar_df = active_sorted.copy()
        bar_colors = [
            "#1D7A8A" if m in DEEP_LEARNING_MODELS else "#5A6B7C" for m in bar_df["Model"]
        ]
        fig_bar = go.Figure(
            go.Bar(
                x=bar_df["Model"].map(_model_label),
                y=bar_df[selected_metric],
                marker_color=bar_colors,
                text=[f"{v:{fmt}}" if pd.notna(v) else "N/A" for v in bar_df[selected_metric]],
                textposition="outside",
                hovertemplate="%{x}<br>" + f"{label}: %{{y:{fmt}}}<extra></extra>",
            )
        )
        _apply_plotly_style(fig_bar, height=340, yaxis_title=label)
        fig_bar.update_layout(
            showlegend=False,
            title=dict(
                text=f"{label} — {'Aggregate' if is_aggregate else scope} (Teal: DL, Slate: Baseline)",
                font=dict(size=12),
            ),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        qlike_df = _sort_for_metric(active_df, "QLIKE", "lower")
        fig_q = go.Figure()
        fig_q.add_trace(
            go.Bar(
                x=qlike_df["Model"].map(_model_label),
                y=qlike_df["QLIKE"],
                name="QLIKE (more negative = better)",
                marker_color="#465C70",
                hovertemplate="%{x}<br>QLIKE: %{y:.4f}<extra></extra>",
            )
        )
        if "Normalized_QLIKE" in qlike_df.columns:
            fig_q.add_trace(
                go.Bar(
                    x=qlike_df["Model"].map(_model_label),
                    y=qlike_df["Normalized_QLIKE"],
                    name="Norm. QLIKE (lower = better)",
                    marker_color="#1D7A8A",
                    hovertemplate="%{x}<br>Norm. QLIKE: %{y:.4f}<extra></extra>",
                )
            )
        _apply_plotly_style(fig_q, height=340, yaxis_title="Loss (Variance Scale)")
        fig_q.update_layout(
            barmode="group",
            title=dict(text="QLIKE & Normalized QLIKE Comparison", font=dict(size=12)),
        )
        st.plotly_chart(fig_q, use_container_width=True)

    # --- Cross-Security Heatmap ---
    st.markdown("## Cross-Security Performance Heatmap")
    st.caption(
        f"Metric: **{label}** ({scale}; {_direction_label(direction)}). "
        "Each cell displays the exact evaluation value from the per-stock CSVs."
    )
    pivot_df = stock_df.pivot(index="Model", columns="Ticker", values=selected_metric)
    model_order = _sort_for_metric(agg_df, selected_metric, direction)["Model"].tolist()
    pivot_df = pivot_df.reindex([m for m in model_order if m in pivot_df.index])

    # Choose colorscale orientation so better values appear in darker teal
    if direction == "lower":
        colorscale = "Teal_r"
        z_vals = pivot_df.to_numpy(dtype=float)
    elif direction == "higher":
        colorscale = "Teal"
        z_vals = pivot_df.to_numpy(dtype=float)
    elif direction == "zero":
        colorscale = "Teal_r"
        z_vals = np.abs(pivot_df.to_numpy(dtype=float))
    else:
        colorscale = "Teal_r"
        z_vals = np.abs(pivot_df.to_numpy(dtype=float) - 1.0)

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
    fig_hm.update_layout(
        height=320,
        margin=dict(l=12, r=12, t=20, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # --- Metric-Specific Rankings Summary ---
    st.markdown("## Metric-Specific Rankings (Aggregate)")
    st.caption(
        "Rank 1 denotes the best value for each metric individually. Ties receive average ranks "
        "(e.g., two models tied for 3rd/4th both receive 3.5). Bias is ranked by |Bias| closeness to 0; "
        "Variability Ratio is ranked by |VR − 1.0| closeness to 1.0. No single universal winner is assigned."
    )
    rank_table = pd.DataFrame({"Model": agg_df["Model"].map(_model_label)})
    for m_key in ("QLIKE", "Normalized_QLIKE", "Vol_MAE", "Vol_RMSE", "Correlation", "Bias", "Variability_Ratio"):
        if m_key in agg_df.columns:
            rank_table[METRIC_SPECS[m_key][0]] = rank_models(
                agg_df, m_key, METRIC_SPECS[m_key][2]
            )
    rank_table = rank_table.sort_values("QLIKE").reset_index(drop=True)
    st.dataframe(rank_table, hide_index=True, use_container_width=True)

    # --- Research Interpretation (Derived Strictly from CSVs) ---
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
