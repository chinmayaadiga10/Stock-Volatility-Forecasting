"""Forecast Diagnostics view: error distributions, dispersion, bias, and identity audits."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import MODEL_DISPLAY_NAMES, DashboardDataset

MODEL_KEYS = ("GARCH", "HV30", "GRU", "LSTM", "TRANSFORMER", "HV5")
DEEP_LEARNING_MODELS = ("GRU", "LSTM", "TRANSFORMER")


def _model_label(model_key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_key, model_key)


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


def _build_pooled_predictions(dataset: DashboardDataset, scope: str) -> pd.DataFrame:
    if scope == "All Securities (Pooled)":
        return pd.concat(list(dataset.predictions.values()), ignore_index=True)
    return dataset.predictions[scope].copy()


def _compute_error_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    actual = df["Target_Actual_Vol_5d"].to_numpy(dtype=float)
    for m in MODEL_KEYS:
        col = f"Pred_{m}_Vol_5d"
        if col not in df.columns:
            continue
        pred = df[col].to_numpy(dtype=float)
        res = pred - actual
        rows.append(
            {
                "Model": _model_label(m),
                "Mean_Residual": float(np.mean(res)),
                "Residual_Std": float(np.std(res, ddof=1)) if len(res) > 1 else float("nan"),
                "Median_Residual": float(np.median(res)),
                "MAE": float(np.mean(np.abs(res))),
                "Max_Abs_Error": float(np.max(np.abs(res))),
                "Pct_Over_Pred": float(np.mean(res > 0) * 100.0),
            }
        )
    return pd.DataFrame(rows)


def render(dataset: DashboardDataset) -> None:
    """Render the Forecast Diagnostics page using validated exported CSVs."""
    st.markdown(
        """
        <div class="terminal-header">
            <div class="terminal-kicker">Forecast Diagnostics &middot; Error &amp; Behaviour Analysis</div>
            <h1 class="terminal-title">Forecast Diagnostics</h1>
            <p class="terminal-subtitle">
                Residual distributions, systematic bias, forecast dispersion, and numerical identity
                audits across five NSE securities and six forecasting approaches.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tickers = sorted(dataset.predictions.keys())
    scope = st.selectbox(
        "Diagnostic Scope",
        options=["All Securities (Pooled)"] + tickers,
        index=0,
    )
    is_pooled = scope == "All Securities (Pooled)"
    df_scope = _build_pooled_predictions(dataset, scope)

    st.caption(
        "Residual convention: **Residual = Predicted Volatility − Actual Volatility** "
        "(positive = over-prediction, negative = under-prediction). "
        "Note: Spike recall and spike precision metrics are **not available** in the exported CSVs and are omitted."
    )

    # --- 1. Forecast Error Diagnostics ---
    st.markdown("## Forecast Error Diagnostics (Volatility Scale)")
    err_summary = _compute_error_summary(df_scope)
    st.dataframe(
        err_summary,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "Mean_Residual": st.column_config.NumberColumn("Mean Residual (Bias)", format="%+.5f"),
            "Residual_Std": st.column_config.NumberColumn("Residual Std. Dev.", format="%.5f"),
            "Median_Residual": st.column_config.NumberColumn("Median Residual", format="%+.5f"),
            "MAE": st.column_config.NumberColumn("Vol MAE", format="%.5f"),
            "Max_Abs_Error": st.column_config.NumberColumn("Max Abs. Error", format="%.5f"),
            "Pct_Over_Pred": st.column_config.NumberColumn("Over-Pred. (%)", format="%.1f%%"),
        },
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_res = go.Figure()
        actual = df_scope["Target_Actual_Vol_5d"]
        for m in MODEL_KEYS:
            col = f"Pred_{m}_Vol_5d"
            if col not in df_scope.columns:
                continue
            color = "#1D7A8A" if m in DEEP_LEARNING_MODELS else "#5A6B7C"
            fig_res.add_trace(
                go.Box(
                    y=df_scope[col] - actual,
                    name=_model_label(m),
                    marker_color=color,
                    boxmean=True,
                    hovertemplate=f"{_model_label(m)}<br>Residual: %{{y:+.5f}}<extra></extra>",
                )
            )
        fig_res.add_hline(y=0.0, line_dash="dash", line_color="rgba(128,128,128,0.65)", line_width=1.2)
        _apply_plotly_style(fig_res, height=340, yaxis_title="Residual (Pred − Actual)")
        fig_res.update_layout(showlegend=False, title=dict(text="Residual Distribution by Model", font=dict(size=12)))
        st.plotly_chart(fig_res, use_container_width=True)

    with c2:
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Box(
                y=actual,
                name="Actual Vol",
                marker_color="#B4652A",
                boxmean=True,
                hovertemplate="Actual Vol: %{y:.5f}<extra></extra>",
            )
        )
        for m in MODEL_KEYS:
            col = f"Pred_{m}_Vol_5d"
            if col not in df_scope.columns:
                continue
            color = "#1D7A8A" if m in DEEP_LEARNING_MODELS else "#5A6B7C"
            fig_dist.add_trace(
                go.Box(
                    y=df_scope[col],
                    name=_model_label(m),
                    marker_color=color,
                    boxmean=True,
                    hovertemplate=f"{_model_label(m)}: %{{y:.5f}}<extra></extra>",
                )
            )
        _apply_plotly_style(fig_dist, height=340, yaxis_title="5-Day Volatility (decimal)")
        fig_dist.update_layout(showlegend=False, title=dict(text="Actual vs Predicted Volatility Dispersion", font=dict(size=12)))
        st.plotly_chart(fig_dist, use_container_width=True)

    # --- 2. Forecast Behaviour Diagnostics ---
    st.markdown("## Forecast Behaviour Diagnostics")
    eval_df = (
        dataset.eval_aggregate.copy()
        if is_pooled
        else dataset.eval_by_stock[dataset.eval_by_stock["Ticker"] == scope].copy()
    )

    b1, b2 = st.columns(2)
    with b1:
        fig_sc = go.Figure()
        for group_name, mask_fn, color in (
            ("Deep Learning", eval_df["Model"].isin(DEEP_LEARNING_MODELS), "#1D7A8A"),
            ("Statistical Baseline", ~eval_df["Model"].isin(DEEP_LEARNING_MODELS), "#5A6B7C"),
        ):
            sub = eval_df[mask_fn]
            fig_sc.add_trace(
                go.Scatter(
                    x=sub["Variability_Ratio"],
                    y=sub["Correlation"],
                    mode="markers+text",
                    name=group_name,
                    text=sub["Model"].map(_model_label),
                    textposition="top center",
                    marker=dict(size=10, color=color),
                    hovertemplate="%{text}<br>Var. Ratio: %{x:.4f}<br>Correlation: %{y:.4f}<extra></extra>",
                )
            )
        fig_sc.add_vline(x=1.0, line_dash="dash", line_color="rgba(128,128,128,0.65)", line_width=1.2)
        _apply_plotly_style(fig_sc, height=330, yaxis_title="Correlation (Actual vs Pred)")
        fig_sc.update_layout(
            xaxis_title="Variability Ratio (Std Pred / Std Actual)",
            title=dict(text="Dispersion vs Correlation", font=dict(size=12)),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with b2:
        bias_df = eval_df.sort_values("Bias").copy()
        bias_colors = np.where(bias_df["Bias"] >= 0, "#3D8B6E", "#B54A4A")
        fig_bias = go.Figure(
            go.Bar(
                x=bias_df["Bias"],
                y=bias_df["Model"].map(_model_label),
                orientation="h",
                marker_color=bias_colors,
                text=[f"{v:+.5f}" for v in bias_df["Bias"]],
                textposition="outside",
                hovertemplate="%{y}<br>Bias: %{x:+.5f}<extra></extra>",
            )
        )
        fig_bias.add_vline(x=0.0, line_color="rgba(128,128,128,0.5)", line_width=1.0)
        _apply_plotly_style(fig_bias, height=330, yaxis_title="")
        fig_bias.update_layout(
            showlegend=False,
            xaxis_title="Mean Bias (Pred − Actual)",
            title=dict(text="Systematic Forecast Bias", font=dict(size=12)),
        )
        st.plotly_chart(fig_bias, use_container_width=True)

    # --- 3. Target & Prediction Identity Audits ---
    st.markdown("## Numerical Identity Audits (|RV − Vol²|)")
    a1, a2 = st.columns([1.0, 1.3])
    with a1:
        st.dataframe(
            dataset.target_identity_audit,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Ticker": st.column_config.TextColumn("Security"),
                "Actual_RV_Identity_Error": st.column_config.NumberColumn(
                    "Max Actual |RV − Vol²|", format="%.2e"
                ),
            },
        )
    with a2:
        pred_audit = (
            dataset.eval_by_stock.groupby("Model", as_index=False)["Pred_RV_Identity_Error"]
            .max()
            .sort_values("Pred_RV_Identity_Error")
        )
        pred_audit["Model"] = pred_audit["Model"].map(_model_label)
        st.dataframe(
            pred_audit,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Model": st.column_config.TextColumn("Model"),
                "Pred_RV_Identity_Error": st.column_config.NumberColumn(
                    "Max Pred |RV − Vol²|", format="%.2e"
                ),
            },
        )

    # --- 4. Research Findings ---
    st.markdown("## Key Diagnostic Observations")
    lowest_vr = eval_df.sort_values("Variability_Ratio").iloc[0]
    most_neg_bias = eval_df.sort_values("Bias").iloc[0]
    most_pos_bias = eval_df.sort_values("Bias", ascending=False).iloc[0]
    max_target_err = float(dataset.target_identity_audit["Actual_RV_Identity_Error"].max())
    max_pred_err = float(dataset.eval_by_stock["Pred_RV_Identity_Error"].max())

    findings = (
        f"- **Dispersion collapse:** {_model_label(lowest_vr['Model'])} shows the lowest variability ratio "
        f"(**{lowest_vr['Variability_Ratio']:.4f}**), meaning its forecasts are heavily smoothed relative to "
        f"realized volatility swings.\n"
        f"- **Systematic bias:** {_model_label(most_neg_bias['Model'])} exhibits the largest under-prediction "
        f"bias (**{most_neg_bias['Bias']:+.5f}**), whereas {_model_label(most_pos_bias['Model'])} exhibits "
        f"the largest over-prediction bias (**{most_pos_bias['Bias']:+.5f}**).\n"
        f"- **Unit consistency:** Maximum `|RV − Vol²|` error is **{max_target_err:.2e}** for targets and "
        f"**{max_pred_err:.2e}** for predictions, confirming consistent decimal volatility/variance scaling."
    )
    st.markdown(f'<div class="findings-box">{findings}</div>', unsafe_allow_html=True)
