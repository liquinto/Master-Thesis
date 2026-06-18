"""Streamlit entry point for the crisis-sentiment dashboard.

Run with:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure sibling modules are importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import theme  # noqa: E402
from aggregation import dedup_sentence_group, with_signed  # noqa: E402
from data_loader import load_doc, load_sentence  # noqa: E402
from panels import (  # noqa: E402
    crisis_comparison,
    entity_frequency,
    example_sentences,
    layer_breakdown,
    method_comparison,
    newspaper_comparison,
    sentiment_by_group,
    sentiment_over_time,
    top_entities,
)

st.set_page_config(
    page_title="Crisis Sentiment Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.apply()

st.title("Sentiment Toward Social Groups in Dutch Crisis News")
st.caption(
    "Comparing document-level and entity-level sentiment across AI, Climate, "
    "Corona, and Migration coverage in Dutch newspapers."
)

# ---- Load + prepare ---------------------------------------------------------
doc = with_signed(load_doc())
sent_raw = with_signed(load_sentence())
sent = dedup_sentence_group(sent_raw)

# ---- Sidebar filters --------------------------------------------------------
st.sidebar.header("Filters")

all_crises = sorted(sent["topic"].cat.categories.tolist() if hasattr(sent["topic"], "cat") else sent["topic"].unique())
all_outlets = sorted(sent["outlet"].cat.categories.tolist() if hasattr(sent["outlet"], "cat") else sent["outlet"].unique())
all_groups = sorted(sent["group"].cat.categories.tolist() if hasattr(sent["group"], "cat") else sent["group"].unique())

sel_crises = st.sidebar.multiselect("Crisis", all_crises, default=all_crises)
sel_outlets = st.sidebar.multiselect("Outlet", all_outlets, default=all_outlets)

min_date = sent["date"].min().date()
max_date = sent["date"].max().date()
date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)


def _apply(df):
    out = df[df["topic"].isin(sel_crises) & df["outlet"].isin(sel_outlets)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        out = out[(out["date"].dt.date >= start) & (out["date"].dt.date <= end)]
    return out


sent_f = _apply(sent)
sent_raw_f = _apply(sent_raw)
doc_f = _apply(doc)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"**Selection size**\n\n"
    f"Sentence rows (dedup): {len(sent_f):,}\n\n"
    f"Sentence rows (raw): {len(sent_raw_f):,}\n\n"
    f"Doc rows: {len(doc_f):,}"
)

# ---- Panels -----------------------------------------------------------------
tabs = st.tabs(
    [
        "Sentiment by Group",
        "Crisis Comparison",
        "Newspaper Comparison",
        "Method Comparison",
        "Sentiment Over Time",
        "Entity Frequency",
        "Top Entities",
        "Layer Breakdown",
        "Example Sentences",
    ]
)
with tabs[0]:
    sentiment_by_group.render(sent_f, doc_f)
with tabs[1]:
    crisis_comparison.render(sent_f, doc_f, all_groups)
with tabs[2]:
    newspaper_comparison.render(sent_f, doc_f, all_groups)
with tabs[3]:
    method_comparison.render(doc_f, sent_f)
with tabs[4]:
    sentiment_over_time.render(sent_f, doc_f, all_groups)
with tabs[5]:
    entity_frequency.render(sent_f)
with tabs[6]:
    top_entities.render(sent_raw_f, all_groups)
with tabs[7]:
    layer_breakdown.render(sent_raw_f)
with tabs[8]:
    example_sentences.render(sent_f, doc_f, all_groups)
