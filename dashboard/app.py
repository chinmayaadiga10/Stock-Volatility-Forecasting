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
from components.styles import apply_terminal_styles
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
        st.markdown("### Research Terminal")
        st.caption("NSE Equity Volatility Forecasting")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        st.caption(
            f"Test Window: {coverage['start_date']} to {coverage['end_date']}\n\n"
            f"Coverage: {coverage['num_stocks']} securities | {coverage['num_models']} models\n\n"
            f"Observations: {coverage['total_observations']:,} stock-days"
        )

    PAGES[selected_page](dataset)


if __name__ == "__main__":
    main()
