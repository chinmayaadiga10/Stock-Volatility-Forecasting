"""Hybrid Quant Research Workstation design system for Streamlit and Plotly.

Supports:
- Light mode (preserved from R1/R2): light workspace (#F6F7F9), deep navy sidebar (#0B1A2B),
  selectively dark chart panels (#0E1C2D).
- Dark mode (true monochrome black/charcoal): #090909 canvas, #050505 sidebar, #171717 surface,
  #202020 secondary surface, #303030 border, #F5F5F5 primary text, #A3A3A3 secondary text,
  #858585 muted labels, #B8A47A restrained accent.
- Centralized 6-model color palette (MODEL_COLORS).
"""

from typing import Dict

import plotly.graph_objects as go
import streamlit as st

# --- Light Mode Tokens (R1/R2 preserved) ---
COLORS: Dict[str, str] = {
    "canvas": "#F6F7F9",
    "surface": "#FFFFFF",
    "ink": "#0F2233",
    "ink_secondary": "#465767",
    "ink_muted": "#647483",
    "border": "#D8DFE6",
    "border_strong": "#BFCAD5",
    "sidebar_bg": "#0B1A2B",
    "sidebar_surface": "#12263C",
    "sidebar_ink": "#E6ECF2",
    "sidebar_muted": "#8FA3B8",
    "sidebar_border": "#1B2F45",
    "accent": "#164B60",
    "accent_bright": "#2FA4B8",
    "positive": "#2F855A",
    "negative": "#B8423F",
    "chart_dark_bg": "#0E1C2D",
    "chart_dark_border": "#1E3248",
    "chart_dark_ink": "#E2E8F0",
    "chart_dark_muted": "#94A3B8",
    "chart_dark_grid": "rgba(148, 163, 184, 0.16)",
    "chart_dark_zero": "rgba(148, 163, 184, 0.42)",
}

# --- True Monochrome Dark Mode Tokens ---
DARK_COLORS: Dict[str, str] = {
    "canvas": "#090909",
    "surface": "#171717",
    "surface_secondary": "#202020",
    "ink": "#F5F5F5",
    "ink_secondary": "#A3A3A3",
    "ink_muted": "#858585",
    "border": "#303030",
    "border_strong": "#424242",
    "sidebar_bg": "#050505",
    "sidebar_surface": "#1A1A1A",
    "sidebar_ink": "#F5F5F5",
    "sidebar_muted": "#858585",
    "sidebar_border": "#262626",
    "accent": "#B8A47A",
    "accent_bright": "#B8A47A",
    "positive": "#4E9A74",
    "negative": "#C45B5B",
    "chart_bg": "#141414",
    "chart_border": "#303030",
    "chart_ink": "#F5F5F5",
    "chart_muted": "#A3A3A3",
    "chart_grid": "rgba(255, 255, 255, 0.08)",
    "chart_zero": "rgba(255, 255, 255, 0.28)",
}

# Consistent 6-model color palette shared across all charts
MODEL_COLORS: Dict[str, str] = {
    "GARCH": "#2FA4B8",        # Muted teal
    "HV30": "#6B9EC2",         # Steel blue
    "HV5": "#8B9BB0",          # Cool slate
    "GRU": "#E08A3C",          # Muted amber
    "LSTM": "#C85A53",         # Muted terracotta
    "TRANSFORMER": "#7E8CC9",  # Restrained indigo-slate
}

ACTUAL_COLOR_DARK = "#F5F5F5"
ACTUAL_COLOR_LIGHT = "#0F2233"


def is_dark_theme() -> bool:
    """Return True if dark mode is active.

    Respects explicit in-app toggle (st.session_state['theme_override']) first,
    and otherwise falls back to Streamlit's native/system theme preference.
    """
    override = st.session_state.get("theme_override")
    if override == "dark":
        return True
    if override == "light":
        return False
    try:
        theme = getattr(st.context, "theme", None)
        if theme is not None and getattr(theme, "type", None) == "dark":
            return True
    except Exception:
        pass
    return False


def toggle_theme() -> None:
    """Toggle the active session theme between Light and Dark modes."""
    st.session_state["theme_override"] = "light" if is_dark_theme() else "dark"


_LIGHT_VARS = """
    :root {
        --qw-canvas: #F6F7F9;
        --qw-surface: #FFFFFF;
        --qw-surface-secondary: #F0F3F6;
        --qw-ink: #0F2233;
        --qw-ink-secondary: #465767;
        --qw-ink-muted: #647483;
        --qw-border: #D8DFE6;
        --qw-border-strong: #BFCAD5;
        --qw-sidebar-bg: #0B1A2B;
        --qw-sidebar-surface: #12263C;
        --qw-sidebar-ink: #E6ECF2;
        --qw-sidebar-muted: #8FA3B8;
        --qw-sidebar-border: #1B2F45;
        --qw-accent: #164B60;
        --qw-accent-bright: #2FA4B8;
        --qw-positive: #2F855A;
        --qw-negative: #B8423F;
        --qw-font: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        --qw-radius: 2px;
    }
"""

_DARK_VARS = """
    :root {
        --qw-canvas: #090909;
        --qw-surface: #171717;
        --qw-surface-secondary: #202020;
        --qw-ink: #F5F5F5;
        --qw-ink-secondary: #A3A3A3;
        --qw-ink-muted: #858585;
        --qw-border: #303030;
        --qw-border-strong: #424242;
        --qw-sidebar-bg: #050505;
        --qw-sidebar-surface: #1A1A1A;
        --qw-sidebar-ink: #F5F5F5;
        --qw-sidebar-muted: #858585;
        --qw-sidebar-border: #262626;
        --qw-accent: #B8A47A;
        --qw-accent-bright: #B8A47A;
        --qw-positive: #4E9A74;
        --qw-negative: #C45B5B;
        --qw-font: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        --qw-radius: 2px;
    }
"""

_BASE_CSS = """
    html, body, [class*="css"] {
        font-family: var(--qw-font);
        color: var(--qw-ink);
    }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: var(--qw-canvas);
        color: var(--qw-ink);
    }

    header[data-testid="stHeader"] {
        background-color: var(--qw-canvas);
        border-bottom: 1px solid var(--qw-border);
    }

    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.75rem;
        max-width: 1260px;
    }

    /* Headings & typography */
    h1, h2, h3 {
        color: var(--qw-ink);
        letter-spacing: -0.015em;
        font-weight: 600;
    }

    h1 { font-size: 1.65rem; margin-bottom: 0.35rem; }

    h2 {
        font-size: 1.02rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--qw-ink);
        margin-top: 1.55rem;
        margin-bottom: 0.65rem;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid var(--qw-border);
    }

    h3 { font-size: 0.96rem; margin-top: 1rem; margin-bottom: 0.4rem; }

    p, li, label, .stMarkdown { color: var(--qw-ink); }

    .stCaption, [data-testid="stCaptionContainer"] {
        color: var(--qw-ink-muted) !important;
        font-size: 0.80rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--qw-sidebar-bg);
        border-right: 1px solid var(--qw-sidebar-border);
    }

    section[data-testid="stSidebar"] > div:first-child { padding-top: 1.35rem; }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: var(--qw-sidebar-ink);
    }

    section[data-testid="stSidebar"] hr {
        border-color: var(--qw-sidebar-border);
        margin: 1rem 0;
    }

    .sidebar-brand {
        padding: 0 0 0.9rem 0;
        border-bottom: 1px solid var(--qw-sidebar-border);
        margin-bottom: 1rem;
    }

    .sidebar-kicker {
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: var(--qw-accent-bright);
        margin-bottom: 0.25rem;
    }

    .sidebar-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: var(--qw-sidebar-ink);
        letter-spacing: -0.01em;
        margin: 0;
        line-height: 1.25;
    }

    .sidebar-sub {
        font-size: 0.78rem;
        color: var(--qw-sidebar-muted);
        margin-top: 0.2rem;
    }

    .sidebar-nav-label {
        font-size: 0.66rem;
        font-weight: 600;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        color: var(--qw-sidebar-muted);
        margin-bottom: 0.45rem;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.2rem; }

    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background-color: transparent;
        border-left: 2px solid transparent;
        border-radius: 0;
        padding: 0.48rem 0.7rem;
        margin: 0;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background-color: var(--qw-sidebar-surface);
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background-color: var(--qw-sidebar-surface);
        border-left: 2px solid var(--qw-accent-bright);
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.89rem;
        font-weight: 500;
        color: var(--qw-sidebar-ink);
        margin: 0;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        font-weight: 600;
        color: #FFFFFF;
    }

    .sidebar-meta {
        margin-top: 1.25rem;
        padding-top: 0.9rem;
        border-top: 1px solid var(--qw-sidebar-border);
        font-size: 0.75rem;
        line-height: 1.65;
        color: var(--qw-sidebar-muted);
        font-variant-numeric: tabular-nums;
    }

    .sidebar-meta strong {
        color: var(--qw-sidebar-ink);
        font-weight: 600;
    }

    /* Terminal masthead */
    .terminal-header {
        background-color: var(--qw-surface);
        border: 1px solid var(--qw-border);
        border-top: 3px solid var(--qw-accent);
        border-radius: var(--qw-radius);
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.15rem;
    }

    .terminal-kicker {
        font-size: 0.69rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: var(--qw-accent);
        margin-bottom: 0.35rem;
    }

    .terminal-title {
        font-size: 1.48rem;
        font-weight: 600;
        color: var(--qw-ink);
        line-height: 1.24;
        margin: 0 0 0.4rem 0;
    }

    .terminal-subtitle {
        font-size: 0.90rem;
        color: var(--qw-ink-secondary);
        line-height: 1.48;
        margin: 0;
    }

    /* Flat metric strip */
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.6rem;
        margin-bottom: 1.15rem;
    }

    @media (max-width: 960px) {
        .metric-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    .metric-cell {
        background-color: var(--qw-surface);
        border: 1px solid var(--qw-border);
        border-radius: var(--qw-radius);
        padding: 0.75rem 0.95rem;
    }

    .metric-label {
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--qw-ink-muted);
        margin-bottom: 0.25rem;
    }

    .metric-value {
        font-size: 1.22rem;
        font-weight: 600;
        color: var(--qw-ink);
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }

    .metric-note {
        font-size: 0.73rem;
        color: var(--qw-ink-muted);
        margin-top: 0.18rem;
        font-variant-numeric: tabular-nums;
    }

    /* Findings & placeholder panels */
    .findings-box, .placeholder-panel {
        background-color: var(--qw-surface);
        border: 1px solid var(--qw-border);
        border-left: 3px solid var(--qw-accent);
        border-radius: var(--qw-radius);
        padding: 0.95rem 1.2rem;
        margin-bottom: 1rem;
        color: var(--qw-ink);
        font-size: 0.90rem;
        line-height: 1.6;
    }

    .findings-list {
        margin: 0;
        padding-left: 1.15rem;
        color: var(--qw-ink);
        font-size: 0.90rem;
        line-height: 1.62;
    }

    .findings-list li { margin-bottom: 0.3rem; }

    [data-testid="stDataFrame"] {
        font-variant-numeric: tabular-nums;
        border: 1px solid var(--qw-border);
        border-radius: var(--qw-radius);
    }

    [data-testid="stExpander"] {
        background-color: var(--qw-surface);
        border: 1px solid var(--qw-border);
        border-radius: var(--qw-radius);
    }
"""

_DARK_ONLY_CSS = """
    /* Dark-mode-only widget overrides (preserves post-R3 monochrome dark mode;
       keeps Light mode using clean pre-R3 native Streamlit widget styling). */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    input, textarea {
        background-color: var(--qw-surface) !important;
        border-color: var(--qw-border-strong) !important;
        border-radius: var(--qw-radius) !important;
        color: var(--qw-ink) !important;
    }

    button[kind="secondary"], .stDownloadButton > button {
        background-color: var(--qw-surface-secondary) !important;
        border: 1px solid var(--qw-border-strong) !important;
        color: var(--qw-ink) !important;
        border-radius: var(--qw-radius) !important;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span {
        color: var(--qw-ink) !important;
    }

    code {
        background-color: var(--qw-surface-secondary);
        color: var(--qw-ink);
        border: 1px solid var(--qw-border);
        padding: 0.08rem 0.28rem;
        border-radius: 2px;
    }
"""


def apply_terminal_styles() -> None:
    """Inject complete Light (pre-R3 restored) or True Monochrome Dark (post-R3 preserved) CSS."""
    if is_dark_theme():
        st.markdown(f"<style>{_DARK_VARS}{_BASE_CSS}{_DARK_ONLY_CSS}</style>", unsafe_allow_html=True)
    else:
        st.markdown(f"<style>{_LIGHT_VARS}{_BASE_CSS}</style>", unsafe_allow_html=True)


def style_plotly_dark(
    fig: go.Figure,
    yaxis_title: str = "",
    xaxis_title: str = "",
    height: int = 360,
    title: str | None = None,
) -> go.Figure:
    """Style a Plotly figure for dark chart panels (charcoal in dark mode, deep slate in light mode)."""
    dark = is_dark_theme()
    bg = DARK_COLORS["chart_bg"] if dark else COLORS["chart_dark_bg"]
    border = DARK_COLORS["chart_border"] if dark else COLORS["chart_dark_border"]
    ink = DARK_COLORS["chart_ink"] if dark else COLORS["chart_dark_ink"]
    muted = DARK_COLORS["chart_muted"] if dark else COLORS["chart_dark_muted"]
    grid = DARK_COLORS["chart_grid"] if dark else COLORS["chart_dark_grid"]
    zero = DARK_COLORS["chart_zero"] if dark else COLORS["chart_dark_zero"]

    layout_kwargs = dict(
        height=height,
        margin=dict(l=14, r=14, t=40 if title else 28, b=18),
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(color=ink, family="-apple-system, Inter, Segoe UI, sans-serif", size=12),
        xaxis=dict(
            title=xaxis_title,
            showgrid=True,
            gridcolor=grid,
            zeroline=False,
            linecolor=border,
            tickfont=dict(color=muted, size=11),
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor=grid,
            zeroline=True,
            zerolinecolor=zero,
            linecolor=border,
            tickfont=dict(color=muted, size=11),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=ink, size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(color=ink, size=13), x=0.01)
    fig.update_layout(**layout_kwargs)
    return fig


def style_plotly_light(
    fig: go.Figure,
    yaxis_title: str = "",
    xaxis_title: str = "",
    height: int = 340,
    title: str | None = None,
) -> go.Figure:
    """Style a Plotly figure to adapt cleanly between light surfaces and monochrome dark mode."""
    if is_dark_theme():
        return style_plotly_dark(fig, yaxis_title=yaxis_title, xaxis_title=xaxis_title, height=height, title=title)
    layout_kwargs = dict(
        height=height,
        margin=dict(l=14, r=14, t=40 if title else 28, b=18),
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font=dict(color=COLORS["ink"], family="-apple-system, Inter, Segoe UI, sans-serif", size=12),
        xaxis=dict(
            title=xaxis_title,
            showgrid=False,
            zeroline=False,
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["ink_secondary"], size=11),
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor="rgba(15, 34, 51, 0.08)",
            zeroline=True,
            zerolinecolor="rgba(15, 34, 51, 0.25)",
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["ink_secondary"], size=11),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=COLORS["ink"], size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(color=COLORS["ink"], size=13), x=0.01)
    fig.update_layout(**layout_kwargs)
    return fig
