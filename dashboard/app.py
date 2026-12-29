"""Main entrypoint for the Stock Volatility Forecasting research dashboard.

Run locally from the repository root with:
    streamlit run dashboard/app.py
"""

from pathlib import Path
import sys

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components.data_loader import (
    DashboardDataError,
    DashboardDataset,
    get_coverage_summary,
    load_dashboard_data,
)
from components.styles import apply_terminal_styles, is_dark_theme, toggle_theme
from views import diagnostics, forecast_explorer, methodology, model_comparison, overview

PAGES = {
    "Overview": overview.render,
    "Forecast Explorer": forecast_explorer.render,
    "Model Comparison": model_comparison.render,
    "Forecast Diagnostics": diagnostics.render,
    "Methodology": methodology.render,
}


@st.cache_data(show_spinner=False)
def _cached_load_data() -> DashboardDataset:
    return load_dashboard_data()


def main() -> None:
    st.set_page_config(
        page_title="Volatility Forecasting Research Terminal",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_terminal_styles()

    try:
        dataset = _cached_load_data()
    except DashboardDataError as exc:
        st.error(f"Dashboard data validation failed: {exc}")
        st.stop()

    coverage = get_coverage_summary(dataset)

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-kicker">Volatility Research</div>
                <div class="sidebar-title">Quant Research Workstation</div>
                <div class="sidebar-sub">NSE Equity Forecasting</div>
            </div>
            <div class="sidebar-nav-label">Sections</div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            index=0,
            label_visibility="collapsed",
        )

        st.markdown(
            f"""
            <div class="sidebar-meta">
                <div><strong>Test Window</strong><br/>{coverage['start_date']} to {coverage['end_date']}</div>
                <div style="margin-top:0.5rem;"><strong>Coverage</strong><br/>{coverage['num_stocks']} securities &middot; {coverage['num_models']} models</div>
                <div style="margin-top:0.5rem;"><strong>Observations</strong><br/>{coverage['total_observations']:,} stock-days</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Compact top-right in-app theme toggle (visible across all five pages)
    dark_active = is_dark_theme()
    _, toggle_col = st.columns([0.92, 0.08])
    with toggle_col:
        if st.button(
            "☀️" if dark_active else "🌙",
            key="in_app_theme_toggle",
            help="Switch to Light mode" if dark_active else "Switch to Dark mode",
            use_container_width=True,
        ):
            toggle_theme()
            st.rerun()

    PAGES[selected_page](dataset)


if __name__ == "__main__":
    main()
