"""Forecast Explorer view: interactive actual vs predicted 5-day volatility analysis."""

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import MODEL_DISPLAY_NAMES, DashboardDataset

MODEL_KEYS = ("GARCH", "HV30", "GRU", "LSTM", "TRANSFORMER", "HV5")


def _model_label(model_key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_key, model_key)


def compute_forecast_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict:
    """Compute volatility-scale summary metrics strictly on the provided slice."""
    n_obs = int(len(actual))
    if n_obs == 0:
        return {
            "n_obs": 0,
            "mean_actual": float("nan"),
            "mean_pred": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "correlation": None,
        }

    actual_arr = actual.to_numpy(dtype=float)
    pred_arr = predicted.to_numpy(dtype=float)
    residuals = pred_arr - actual_arr

    mean_actual = float(np.mean(actual_arr))
    mean_pred = float(np.mean(pred_arr))
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    bias = float(np.mean(residuals))

    correlation: Optional[float] = None
    if n_obs >= 2:
        std_a = float(np.std(actual_arr))
        std_p = float(np.std(pred_arr))
        if std_a > 0.0 and std_p > 0.0:
            corr_val = float(np.corrcoef(actual_arr, pred_arr)[0, 1])
            if np.isfinite(corr_val):
                correlation = corr_val

    return {
        "n_obs": n_obs,
        "mean_actual": mean_actual,
        "mean_pred": mean_pred,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "correlation": correlation,
    }


def _apply_plotly_terminal_theme(fig: go.Figure, yaxis_title: str, height: int = 380) -> go.Figure:
    """Apply transparent, theme-adaptive institutional styling to a Plotly figure."""
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=28, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=12),
        ),
        xaxis=dict(
            title="Date",
            showgrid=True,
            gridcolor="rgba(128,128,128,0.18)",
            zeroline=False,
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor="rgba(128,128,128,0.18)",
            zeroline=True,
            zerolinecolor="rgba(128,128,128,0.35)",
            tickformat=".4f",
        ),
    )
    return fig


def render(dataset: DashboardDataset) -> None:
    """Render the interactive Forecast Explorer page."""
    st.markdown(
        """
        <div class="terminal-header">
            <div class="terminal-kicker">Forecast Explorer &middot; Out-of-Sample Series</div>
            <h1 class="terminal-title">Forecast Explorer</h1>
            <p class="terminal-subtitle">
                Interactive examination of out-of-sample five-day realized volatility forecasts
                across NSE securities and forecasting approaches.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tickers = list(dataset.predictions.keys())
    if not tickers:
        st.error("No prediction datasets are available.")
        return

    # --- Controls ---
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.6, 1.2])
    with c1:
        selected_ticker = st.selectbox("Security", options=tickers, index=0)

    df_stock = dataset.predictions[selected_ticker]
    available_models = [m for m in MODEL_KEYS if f"Pred_{m}_Vol_5d" in df_stock.columns]
    if not available_models:
        st.error(f"No forecast columns found for {selected_ticker}.")
        return

    with c2:
        selected_model = st.selectbox(
            "Forecasting Approach",
            options=available_models,
            index=0,
            format_func=_model_label,
        )

    min_date = df_stock["Date"].min().date()
    max_date = df_stock["Date"].max().date()
    with c3:
        date_selection = st.date_input(
            "Test Period",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    overlay_options = ["None"] + [m for m in available_models if m != selected_model]
    with c4:
        overlay_model = st.selectbox(
            "Compare With (Optional)",
            options=overlay_options,
            index=0,
            format_func=lambda m: "None" if m == "None" else _model_label(m),
        )

    show_markers = st.checkbox("Show point markers on primary chart", value=False)

    # Parse date range safely
    if isinstance(date_selection, tuple) and len(date_selection) == 2:
        start_date, end_date = date_selection
    elif isinstance(date_selection, tuple) and len(date_selection) == 1:
        start_date = end_date = date_selection[0]
    else:
        start_date = end_date = date_selection

    if start_date > end_date:
        st.warning("Start date must be on or before end date. Please adjust the test period filter.")
        return

    mask = (df_stock["Date"].dt.date >= start_date) & (df_stock["Date"].dt.date <= end_date)
    filtered = df_stock.loc[mask].copy()

    if filtered.empty:
        st.warning("No observations fall within the selected date range.")
        return

    pred_col = f"Pred_{selected_model}_Vol_5d"
    filtered["Residual"] = filtered[pred_col] - filtered["Target_Actual_Vol_5d"]
    filtered["Abs_Error"] = filtered["Residual"].abs()

    # --- Summary Metrics (filtered slice only, volatility scale) ---
    metrics = compute_forecast_metrics(filtered["Target_Actual_Vol_5d"], filtered[pred_col])
    corr_display = f"{metrics['correlation']:.4f}" if metrics["correlation"] is not None else "N/A"

    st.markdown(
        f"""
        <div class="metric-strip" style="grid-template-columns: repeat(6, minmax(0, 1fr));">
            <div class="metric-cell">
                <div class="metric-label">Observations</div>
                <div class="metric-value">{metrics['n_obs']:,}</div>
                <div class="metric-note">{start_date} to {end_date}</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Mean Actual Vol</div>
                <div class="metric-value">{metrics['mean_actual']:.5f}</div>
                <div class="metric-note">5-day realized vol</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Mean Pred Vol</div>
                <div class="metric-value">{metrics['mean_pred']:.5f}</div>
                <div class="metric-note">{_model_label(selected_model)}</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Vol MAE</div>
                <div class="metric-value">{metrics['mae']:.5f}</div>
                <div class="metric-note">Filtered slice</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Vol RMSE</div>
                <div class="metric-value">{metrics['rmse']:.5f}</div>
                <div class="metric-note">Filtered slice</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Correlation</div>
                <div class="metric-value">{corr_display}</div>
                <div class="metric-note">Pearson r (actual vs pred)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Primary Chart: Actual vs Predicted Volatility ---
    st.markdown("## Actual vs Predicted 5-Day Realized Volatility")
    mode_str = "lines+markers" if show_markers else "lines"

    fig_main = go.Figure()
    fig_main.add_trace(
        go.Scatter(
            x=filtered["Date"],
            y=filtered["Target_Actual_Vol_5d"],
            mode=mode_str,
            name="Actual Volatility",
            line=dict(color="#5A6B7C", width=1.6),
            marker=dict(size=4),
            hovertemplate="Actual: %{y:.5f}<extra></extra>",
        )
    )
    fig_main.add_trace(
        go.Scatter(
            x=filtered["Date"],
            y=filtered[pred_col],
            mode=mode_str,
            name=f"{_model_label(selected_model)} Forecast",
            line=dict(color="#1D7A8A", width=2.0),
            marker=dict(size=4),
            hovertemplate=f"{_model_label(selected_model)}: %{{y:.5f}}<extra></extra>",
        )
    )

    if overlay_model != "None":
        overlay_col = f"Pred_{overlay_model}_Vol_5d"
        fig_main.add_trace(
            go.Scatter(
                x=filtered["Date"],
                y=filtered[overlay_col],
                mode="lines",
                name=f"{_model_label(overlay_model)} Forecast",
                line=dict(color="#B4652A", width=1.4, dash="dot"),
                hovertemplate=f"{_model_label(overlay_model)}: %{{y:.5f}}<extra></extra>",
            )
        )

    _apply_plotly_terminal_theme(fig_main, yaxis_title="5-Day Volatility (decimal)", height=410)
    st.plotly_chart(fig_main, use_container_width=True)

    # --- Forecast Error Analysis ---
    st.markdown("## Forecast Error Analysis")
    st.caption(
        f"Convention: Residual = Predicted Volatility − Actual Volatility "
        f"(positive = over-prediction, negative = under-prediction). "
        f"Filtered mean residual (bias): {metrics['bias']:+.5f} | "
        f"Mean absolute error: {metrics['mae']:.5f}."
    )

    err_col1, err_col2 = st.columns([1.35, 1.0])

    with err_col1:
        res_colors = np.where(filtered["Residual"] >= 0, "#3D8B6E", "#B54A4A")
        fig_res = go.Figure()
        fig_res.add_trace(
            go.Bar(
                x=filtered["Date"],
                y=filtered["Residual"],
                name="Residual",
                marker_color=res_colors,
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Residual: %{y:+.5f}<extra></extra>",
            )
        )
        _apply_plotly_terminal_theme(fig_res, yaxis_title="Residual (Pred − Actual)", height=310)
        fig_res.update_layout(showlegend=False, title=dict(text="Residuals Over Time", font=dict(size=13)))
        st.plotly_chart(fig_res, use_container_width=True)

    with err_col2:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Histogram(
                x=filtered["Residual"],
                nbinsx=min(30, max(8, len(filtered) // 10)),
                name="Residual Count",
                marker_color="#1D7A8A",
                opacity=0.82,
                hovertemplate="Residual bin: %{x:.5f}<br>Count: %{y}<extra></extra>",
            )
        )
        fig_hist.add_vline(x=0.0, line_dash="dash", line_color="rgba(128,128,128,0.65)", line_width=1.2)
        _apply_plotly_terminal_theme(fig_hist, yaxis_title="Observations", height=310)
        fig_hist.update_layout(
            showlegend=False,
            hovermode="closest",
            xaxis_title="Residual (Pred − Actual)",
            title=dict(text="Residual Distribution", font=dict(size=13)),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # --- Observation-Level Data & CSV Export ---
    with st.expander("Observation-Level Data", expanded=False):
        table_df = pd.DataFrame(
            {
                "Date": filtered["Date"].dt.strftime("%Y-%m-%d"),
                "Security": filtered["Ticker"],
                "Actual_Vol_5d": filtered["Target_Actual_Vol_5d"],
                f"Pred_{selected_model}_Vol_5d": filtered[pred_col],
                "Residual": filtered["Residual"],
                "Abs_Error": filtered["Abs_Error"],
            }
        )
        st.dataframe(
            table_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Actual_Vol_5d": st.column_config.NumberColumn("Actual Vol (5d)", format="%.6f"),
                f"Pred_{selected_model}_Vol_5d": st.column_config.NumberColumn(
                    f"{_model_label(selected_model)} Forecast", format="%.6f"
                ),
                "Residual": st.column_config.NumberColumn("Residual (Pred − Actual)", format="%+.6f"),
                "Abs_Error": st.column_config.NumberColumn("Absolute Error", format="%.6f"),
            },
        )
        csv_bytes = table_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Observations (CSV)",
            data=csv_bytes,
            file_name=f"{selected_ticker}_{selected_model}_forecasts_{start_date}_{end_date}.csv",
            mime="text/csv",
        )
