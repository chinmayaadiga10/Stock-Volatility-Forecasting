"""Theme-aware institutional quantitative research terminal styling for Streamlit.

Uses Streamlit's native CSS theme variables so Light, Dark, and System modes
render cleanly with appropriate contrast while preserving a restrained, flat,
editorial research layout.
"""

import streamlit as st

CUSTOM_CSS = """
<style>
    /* Global typography & spacing (colors inherited from Streamlit theme) */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", Roboto, Helvetica, Arial, sans-serif;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Sidebar separation using active theme border */
    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--border-color, rgba(128, 128, 128, 0.25));
    }

    section[data-testid="stSidebar"] .stRadio label {
        font-size: 0.92rem;
        font-weight: 500;
        padding: 0.25rem 0;
    }

    /* Headings follow Streamlit theme text color */
    h1, h2, h3 {
        color: var(--text-color);
        letter-spacing: -0.015em;
        font-weight: 600;
    }

    h1 {
        font-size: 1.8rem;
        margin-bottom: 0.35rem;
    }

    h2 {
        font-size: 1.15rem;
        margin-top: 1.6rem;
        margin-bottom: 0.65rem;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid var(--border-color, rgba(128, 128, 128, 0.28));
    }

    h3 {
        font-size: 0.98rem;
        margin-top: 1rem;
        margin-bottom: 0.4rem;
    }

    /* Terminal-style metadata header */
    .terminal-header {
        background-color: var(--secondary-background-color);
        border: 1px solid var(--border-color, rgba(128, 128, 128, 0.28));
        border-top: 3px solid var(--primary-color, #164B60);
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }

    .terminal-kicker {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--primary-color, #164B60);
        margin-bottom: 0.4rem;
    }

    .terminal-title {
        font-size: 1.55rem;
        font-weight: 600;
        color: var(--text-color);
        line-height: 1.25;
        margin: 0 0 0.5rem 0;
    }

    .terminal-subtitle {
        font-size: 0.92rem;
        color: var(--text-color);
        opacity: 0.78;
        line-height: 1.5;
        margin: 0;
    }

    /* Institutional metric strip */
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.25rem;
    }

    @media (max-width: 900px) {
        .metric-strip {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    .metric-cell {
        background-color: var(--secondary-background-color);
        border: 1px solid var(--border-color, rgba(128, 128, 128, 0.28));
        padding: 0.85rem 1rem;
    }

    .metric-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: var(--text-color);
        opacity: 0.70;
        margin-bottom: 0.3rem;
    }

    .metric-value {
        font-size: 1.28rem;
        font-weight: 600;
        color: var(--text-color);
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }

    .metric-note {
        font-size: 0.76rem;
        color: var(--text-color);
        opacity: 0.68;
        margin-top: 0.2rem;
        font-variant-numeric: tabular-nums;
    }

    /* Findings panel */
    .findings-box {
        background-color: var(--secondary-background-color);
        border: 1px solid var(--border-color, rgba(128, 128, 128, 0.28));
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }

    .findings-list {
        margin: 0;
        padding-left: 1.15rem;
        color: var(--text-color);
        font-size: 0.91rem;
        line-height: 1.65;
    }

    .findings-list li {
        margin-bottom: 0.35rem;
    }

    /* Tabular numerals in data tables */
    [data-testid="stDataFrame"] {
        font-variant-numeric: tabular-nums;
    }

    /* Placeholder banner for unimplemented analytical sections */
    .placeholder-panel {
        background-color: var(--secondary-background-color);
        border: 1px solid var(--border-color, rgba(128, 128, 128, 0.28));
        border-left: 3px solid var(--primary-color, #164B60);
        padding: 1.1rem 1.35rem;
        color: var(--text-color);
        font-size: 0.92rem;
        line-height: 1.55;
    }
</style>
"""


def apply_terminal_styles() -> None:
    """Inject theme-aware institutional research terminal CSS into Streamlit."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
