"""Forecast Diagnostics view: error distributions, ACF, dispersion, bias, and identity audits."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import MODEL_DISPLAY_NAMES, DashboardDataset
from components.styles import ACTUAL_COLOR_DARK, MODEL_COLORS, style_plotly_dark

MODEL_KEYS = ("GARCH", "HV30", "GRU", "LSTM", "TRANSFORMER", "HV5")


def _model_label(model_key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_key, model_key)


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


def _compute_acf(series: np.ndarray, max_lag: int = 15) -> np.ndarray:
    """Compute sample autocorrelation for lags 1..max_lag."""
    x = np.asarray(series, dtype=float)
    x = x - np.mean(x)
    denom = float(np.dot(x, x))
    if denom <= 0.0 or len(x) <= 1:
        return np.zeros(max_lag, dtype=float)
    lags = min(max_lag, len(x) - 1)
    acf_vals = np.array([float(np.dot(x[:-k], x[k:]) / denom) for k in range(1, lags + 1)])
    return acf_vals


def render(dataset: DashboardDataset) -> None:
    """Render the Forecast Diagnostics page using validated exported CSVs."""
    st.markdown(
        """
        <div class="terminal-header">
            <div class="terminal-kicker">Forecast Diagnostics &middot; Error &amp; Behaviour Analysis</div>
            <h1 class="terminal-title">Forecast Diagnostics</h1>
            <p class="terminal-subtitle">
                Residual distributions, autocorrelation structure, systematic bias, forecast dispersion,
                and numerical identity audits across five NSE securities and six forecasting approaches.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tickers = sorted(dataset.predictions.keys())
    c_scope, c_model = st.columns([1.3, 1.0])
    with c_scope:
        scope = st.selectbox(
            "Diagnostic Scope",
            options=["All Securities (Pooled)"] + tickers,
            index=0,
        )
    with c_model:
        acf_model = st.selectbox(
            "Model for Time-Series & ACF Inspection",
            options=list(MODEL_KEYS),
            index=0,
            format_func=_model_label,
        )

    is_pooled = scope == "All Securities (Pooled)"
    df_scope = _build_pooled_predictions(dataset, scope)

    st.caption(
        "Residual convention: **Residual = Predicted Volatility − Actual Volatility** "
        "(positive = over-prediction, negative = under-prediction). "
        "Spike recall/precision metrics are not exported in the project CSVs and are omitted."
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
    actual = df_scope["Target_Actual_Vol_5d"]
    with c1:
        fig_res = go.Figure()
        for m in MODEL_KEYS:
            col = f"Pred_{m}_Vol_5d"
            if col not in df_scope.columns:
                continue
            fig_res.add_trace(
                go.Box(
                    y=df_scope[col] - actual,
                    name=_model_label(m),
                    marker_color=MODEL_COLORS.get(m, "#6B9EC2"),
                    boxmean=True,
                    hovertemplate=f"{_model_label(m)}<br>Residual: %{{y:+.5f}}<extra></extra>",
                )
            )
        fig_res.add_hline(y=0.0, line_dash="dash", line_color="rgba(226,232,240,0.55)", line_width=1.2)
        style_plotly_dark(
            fig_res,
            yaxis_title="Residual (Pred − Actual)",
            height=340,
            title="Residual Distribution by Model",
        )
        fig_res.update_layout(showlegend=False, xaxis=dict(showgrid=False))
        st.plotly_chart(fig_res, use_container_width=True)

    with c2:
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Box(
                y=actual,
                name="Actual Vol",
                marker_color=ACTUAL_COLOR_DARK,
                boxmean=True,
                hovertemplate="Actual Vol: %{y:.5f}<extra></extra>",
            )
        )
        for m in MODEL_KEYS:
            col = f"Pred_{m}_Vol_5d"
            if col not in df_scope.columns:
                continue
            fig_dist.add_trace(
                go.Box(
                    y=df_scope[col],
                    name=_model_label(m),
                    marker_color=MODEL_COLORS.get(m, "#6B9EC2"),
                    boxmean=True,
                    hovertemplate=f"{_model_label(m)}: %{{y:.5f}}<extra></extra>",
                )
            )
        style_plotly_dark(
            fig_dist,
            yaxis_title="5-Day Volatility (decimal)",
            height=340,
            title="Actual vs Predicted Volatility Dispersion",
        )
        fig_dist.update_layout(showlegend=False, xaxis=dict(showgrid=False))
        st.plotly_chart(fig_dist, use_container_width=True)

    # --- 2. Residual Autocorrelation & Serial Structure ---
    st.markdown(f"## Residual Autocorrelation ({_model_label(acf_model)})")
    if is_pooled:
        st.info(
            "Select an individual security above to compute lag-ordered residual autocorrelation (ACF). "
            "Pooling multiple stocks concatenates non-contiguous time series."
        )
    else:
        residuals_series = (
            df_scope[f"Pred_{acf_model}_Vol_5d"].to_numpy(dtype=float)
            - df_scope["Target_Actual_Vol_5d"].to_numpy(dtype=float)
        )
        acf_vals = _compute_acf(residuals_series, max_lag=15)
        lags = list(range(1, len(acf_vals) + 1))
        bound = 1.96 / np.sqrt(len(residuals_series)) if len(residuals_series) > 0 else 0.0

        fig_acf = go.Figure()
        fig_acf.add_trace(
            go.Bar(
                x=lags,
                y=acf_vals,
                marker_color=MODEL_COLORS.get(acf_model, "#2FA4B8"),
                hovertemplate="Lag %{x}<br>ACF: %{y:+.4f}<extra></extra>",
            )
        )
        fig_acf.add_hline(y=bound, line_dash="dash", line_color="rgba(226,232,240,0.55)", line_width=1.0)
        fig_acf.add_hline(y=-bound, line_dash="dash", line_color="rgba(226,232,240,0.55)", line_width=1.0)
        style_plotly_dark(
            fig_acf,
            yaxis_title="Autocorrelation",
            xaxis_title="Lag (trading days)",
            height=290,
            title=f"{scope} — {_model_label(acf_model)} Residual ACF (95% White-Noise Bound: ±{bound:.3f})",
        )
        fig_acf.update_layout(showlegend=False, xaxis=dict(dtick=1, showgrid=False))
        st.plotly_chart(fig_acf, use_container_width=True)
        st.caption(
            "Note: Because 5-day forward volatility targets overlap across consecutive days, "
            "short-lag residual autocorrelation (lags 1–4) is structurally expected even for well-specified models."
        )

    # --- 3. Forecast Behaviour Diagnostics ---
    st.markdown("## Forecast Behaviour Diagnostics")
    eval_df = (
        dataset.eval_aggregate.copy()
        if is_pooled
        else dataset.eval_by_stock[dataset.eval_by_stock["Ticker"] == scope].copy()
    )

    b1, b2 = st.columns(2)
    with b1:
        fig_sc = go.Figure()
        for _, row in eval_df.iterrows():
            m = row["Model"]
            fig_sc.add_trace(
                go.Scatter(
                    x=[row["Variability_Ratio"]],
                    y=[row["Correlation"]],
                    mode="markers+text",
                    name=_model_label(m),
                    text=[_model_label(m)],
                    textposition="top center",
                    marker=dict(size=11, color=MODEL_COLORS.get(m, "#6B9EC2")),
                    hovertemplate=f"{_model_label(m)}<br>Var. Ratio: %{{x:.4f}}<br>Correlation: %{{y:.4f}}<extra></extra>",
                )
            )
        fig_sc.add_vline(x=1.0, line_dash="dash", line_color="rgba(226,232,240,0.55)", line_width=1.2)
        style_plotly_dark(
            fig_sc,
            yaxis_title="Correlation (Actual vs Pred)",
            xaxis_title="Variability Ratio (Std Pred / Std Actual)",
            height=330,
            title="Dispersion vs Correlation",
        )
        fig_sc.update_layout(showlegend=False)
        st.plotly_chart(fig_sc, use_container_width=True)

    with b2:
        bias_df = eval_df.sort_values("Bias").copy()
        bias_colors = np.where(bias_df["Bias"] >= 0, "#4E9A74", "#C45B5B")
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
        fig_bias.add_vline(x=0.0, line_color="rgba(226,232,240,0.55)", line_width=1.0)
        style_plotly_dark(
            fig_bias,
            yaxis_title="",
            xaxis_title="Mean Bias (Pred − Actual)",
            height=330,
            title="Systematic Forecast Bias",
        )
        fig_bias.update_layout(showlegend=False, xaxis=dict(showgrid=True))
        st.plotly_chart(fig_bias, use_container_width=True)

    # --- 4. Numerical Identity Audits ---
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

    # --- 5. Key Diagnostic Observations ---
    st.markdown("## Key Diagnostic Observations")
    lowest_vr = eval_df.sort_values("Variability_Ratio").iloc[0]
    most_neg_bias = eval_df.sort_values("Bias").iloc[0]
    most_pos_bias = eval_df.sort_values("Bias", ascending=False).iloc[0]
    max_target_err = float(dataset.target_identity_audit["Actual_RV_Identity_Error"].max())
    max_pred_err = float(dataset.eval_by_stock["Pred_RV_Identity_Error"].max())

    findings = (
        f"- **Dispersion collapse:** {_model_label(lowest_vr['Model'])} shows the lowest variability ratio "
        f"(**{lowest_vr['Variability_Ratio']:.4f}**), indicating pronounced smoothing relative to realized volatility swings.\n"
        f"- **Systematic bias:** {_model_label(most_neg_bias['Model'])} shows the largest under-prediction "
        f"bias (**{most_neg_bias['Bias']:+.5f}**), while {_model_label(most_pos_bias['Model'])} shows "
        f"the largest over-prediction bias (**{most_pos_bias['Bias']:+.5f}**).\n"
        f"- **Unit consistency:** Maximum `|RV − Vol²|` error is **{max_target_err:.2e}** for targets and "
        f"**{max_pred_err:.2e}** for predictions."
    )
    st.markdown(f'<div class="findings-box">{findings}</div>', unsafe_allow_html=True)
