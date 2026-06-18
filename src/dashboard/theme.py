"""Utrecht University corporate styling for the Streamlit dashboard.

Dark-mode variant: keeps the UU palette (yellow accent, red emphasis,
secondary palette for data viz) but on a near-black background, since yellow
is hard on white but pops against dark.

Source: ../../style_guidelines.md
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---- Primary palette --------------------------------------------------------
UU_YELLOW = "#FFCC00"
UU_RED = "#CC0000"
UU_BLACK = "#000000"
UU_WHITE = "#FFFFFF"

# ---- Secondary palette (charts, infographics) -------------------------------
UU_PURPLE = "#762CD1"
UU_MAGENTA = "#F02198"
UU_ORANGE = "#FF6E00"
UU_LIME = "#99D000"
UU_GREEN = "#32AB27"
UU_CYAN = "#009ED4"
UU_NAVY = "#1C4181"
UU_BROWN = "#AD643B"
UU_GREY = "#757575"

# ---- Dark-theme surface colours --------------------------------------------
# Mirror .streamlit/config.toml so Plotly charts blend into the page.
BG_PAGE = "#0E1117"
BG_SURFACE = "#1A1D24"
FG_TEXT = "#FAFAFA"
FG_MUTED = "#BBBBBB"
GRID = "#2A2E36"

# Categorical sequence tuned for dark backgrounds. Yellow leads, matching the
# UU brand directive that yellow should dominate visual compositions; the
# remaining hues are sequenced by perceived brightness on dark.
UU_CATEGORICAL = [
    UU_YELLOW,
    UU_CYAN,
    UU_ORANGE,
    UU_LIME,
    UU_MAGENTA,
    UU_GREEN,
    UU_PURPLE,
    UU_RED,
    UU_BROWN,
    "#AAAAAA",
]

# Diverging scale for signed sentiment in [-1, 1]: UU Red → UU Yellow → UU
# Green. Yellow at the midpoint keeps neutral values visible on dark and
# pulls every step of the scale into the UU brand palette.
UU_DIVERGING = [
    [0.0, UU_RED],
    [0.5, UU_YELLOW],
    [1.0, UU_GREEN],
]


def _register_plotly_template() -> None:
    """Register and activate a UU-branded default Plotly template."""
    template = go.layout.Template(
        layout=go.Layout(
            font=dict(family="Open Sans, Arial, sans-serif", color=FG_TEXT, size=13),
            title=dict(
                font=dict(family="Merriweather, Georgia, serif", color=FG_TEXT, size=18)
            ),
            colorway=UU_CATEGORICAL,
            paper_bgcolor=BG_PAGE,
            plot_bgcolor=BG_PAGE,
            xaxis=dict(
                showline=True,
                linecolor=FG_MUTED,
                linewidth=1,
                ticks="outside",
                tickcolor=FG_MUTED,
                tickfont=dict(color=FG_TEXT),
                gridcolor=GRID,
                zerolinecolor=FG_MUTED,
                zerolinewidth=1,
            ),
            yaxis=dict(
                showline=True,
                linecolor=FG_MUTED,
                linewidth=1,
                ticks="outside",
                tickcolor=FG_MUTED,
                tickfont=dict(color=FG_TEXT),
                gridcolor=GRID,
                zerolinecolor=FG_MUTED,
                zerolinewidth=1,
            ),
            legend=dict(
                bgcolor="rgba(26,29,36,0.9)",
                bordercolor=GRID,
                borderwidth=0,
                font=dict(color=FG_TEXT),
            ),
            colorscale=dict(diverging=UU_DIVERGING),
        )
    )
    pio.templates["uu"] = template
    pio.templates.default = "uu"


_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Merriweather:wght@400;700&family=Open+Sans:wght@400;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, .stApp {{
    font-family: 'Open Sans', Arial, sans-serif;
    color: {FG_TEXT};
}}

h1, h2, h3, h4, h5, h6,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {{
    font-family: 'Merriweather', Georgia, serif;
    color: {FG_TEXT};
    font-weight: 700;
}}

/* Yellow underline accent for the main title, the UU signature device. */
h1, .stMarkdown h1 {{
    border-bottom: 4px solid {UU_YELLOW};
    padding-bottom: 0.4rem;
}}

/* Streamlit tab styling: active tab gets a yellow indicator. */
.stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {{
    color: {UU_YELLOW} !important;
    border-bottom-color: {UU_YELLOW} !important;
}}
.stTabs [data-baseweb="tab-list"] button {{
    font-family: 'Open Sans', Arial, sans-serif;
    font-weight: 600;
    color: {FG_MUTED};
}}

/* Buttons: yellow background with black text for maximum contrast on dark. */
.stButton > button, .stDownloadButton > button {{
    background-color: {UU_YELLOW};
    color: {UU_BLACK};
    border: 1px solid {UU_YELLOW};
    font-weight: 600;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background-color: {UU_RED};
    color: {UU_WHITE};
    border-color: {UU_RED};
}}

/* Sidebar: thin yellow right edge as a brand accent. */
section[data-testid="stSidebar"] {{
    border-right: 3px solid {UU_YELLOW};
}}

/* Multiselect chips and other BaseWeb tags inherit primaryColor (yellow)
   as background but default to white text, so force black for legibility. */
[data-baseweb="tag"], [data-baseweb="tag"] span, [data-baseweb="tag"] div {{
    background-color: {UU_YELLOW} !important;
    color: {UU_BLACK} !important;
}}
[data-baseweb="tag"] svg, [data-baseweb="tag"] path {{
    fill: {UU_BLACK} !important;
    stroke: {UU_BLACK} !important;
}}

/* Slider value bubble sits on the yellow thumb, so keep its number readable. */
[data-testid="stSlider"] [role="slider"] ~ div,
[data-testid="stSlider"] [data-baseweb="slider"] div[style*="background"] {{
    color: {UU_BLACK} !important;
}}
</style>
"""


def _patch_plotly_chart() -> None:
    """Make `st.plotly_chart` default to `theme=None`.

    Streamlit's built-in `theme="streamlit"` overrides any custom Plotly
    template, so we'd never see the UU palette without this. Callers that
    explicitly pass `theme=` still win.
    """
    original = st.plotly_chart

    def patched(*args, **kwargs):
        kwargs.setdefault("theme", None)
        return original(*args, **kwargs)

    st.plotly_chart = patched


def apply() -> None:
    """Apply UU styling: register Plotly template and inject CSS.

    Call once, immediately after `st.set_page_config`.
    """
    _register_plotly_template()
    _patch_plotly_chart()
    st.markdown(_CSS, unsafe_allow_html=True)
