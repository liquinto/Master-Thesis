import re

import pandas as pd
import streamlit as st

from data_loader import load_article_bodies
from utils import pretty_group

N_SENT_EXAMPLES = 10
N_DOC_EXAMPLES = 5


def _highlight_one(text: str, entity: str) -> str:
    try:
        return re.sub(re.escape(entity), f"**:orange[{entity}]**", text, count=1)
    except re.error:
        return text


def _highlight_all(text: str, entities) -> str:
    """Highlight every occurrence of each entity in one pass via an alternation
    regex. Sorting alternatives longest-first means overlapping entity names
    (e.g. 'Jean-Claude Juncker' vs 'Juncker') are matched as the longer span."""
    if not isinstance(text, str):
        return ""
    seen = sorted(
        {e for e in entities if isinstance(e, str) and e.strip()},
        key=len,
        reverse=True,
    )
    if not seen:
        return text
    pattern = "|".join(re.escape(e) for e in seen)
    try:
        return re.sub(pattern, lambda m: f"**:orange[{m.group(0)}]**", text)
    except re.error:
        return text


def _render_sentence_examples(sent_f, group, polarity):
    df = sent_f[(sent_f["group"] == group) & (sent_f["sentiment"] == polarity)]
    if df.empty:
        st.warning("No sentences match.")
        return
    n = min(N_SENT_EXAMPLES, len(df))
    sample = df.sample(n=n, random_state=42)
    for _, row in sample.iterrows():
        highlighted = _highlight_one(row["sentence"], row["entity_text"])
        st.markdown(f"> {highlighted}")
        date_str = (
            row["date"].strftime("%Y-%m-%d")
            if hasattr(row["date"], "strftime")
            else str(row["date"])
        )
        st.caption(
            f"{row['outlet']} · {date_str} · {row['topic']} · "
            f"entity: *{row['entity_text']}* ({row['entity_type']}, layer: {row['layer']}) · "
            f"sentence score: {row['sentiment_score']:.3f}"
        )
        st.divider()


def _render_document_examples(sent_f, doc_f, group, polarity):
    matching = doc_f[doc_f["sentiment"] == polarity]
    group_articles = set(sent_f.loc[sent_f["group"] == group, "article_id"].unique())
    matching = matching[matching["article_id"].isin(group_articles)]
    if matching.empty:
        st.warning("No articles match.")
        return

    n = min(N_DOC_EXAMPLES, len(matching))
    sampled = matching.sample(n=n, random_state=42)
    bodies = load_article_bodies()

    for _, row in sampled.iterrows():
        aid = int(row["article_id"])
        if aid >= len(bodies):
            continue
        body = bodies.iat[aid]
        if not isinstance(body, str):
            continue
        entities = (
            sent_f.loc[
                (sent_f["article_id"] == aid) & (sent_f["group"] == group),
                "entity_text",
            ]
            .dropna()
            .unique()
            .tolist()
        )
        highlighted = _highlight_all(body, entities)
        date_str = (
            row["date"].strftime("%Y-%m-%d")
            if hasattr(row["date"], "strftime")
            else str(row["date"])
        )
        header = (
            f"{row['outlet']} · {date_str} · {row['topic']} · "
            f"article score: {row['sentiment_score']:.3f} · {len(entities)} mention(s)"
        )
        with st.expander(header, expanded=False):
            st.markdown(highlighted)


def render(sent_f, doc_f, all_groups):
    st.subheader("Example Sentences")
    st.caption(
        "Entity-level samples individual sentences whose own label matches the polarity. "
        "Document-level samples full articles whose article-level label matches; "
        "all entity mentions of the selected group are highlighted inline."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        group = st.selectbox(
            "Group",
            sorted(all_groups),
            format_func=pretty_group,
            key="ex_group",
        )
    with c2:
        polarity = st.radio(
            "Sentiment",
            ["positive", "negative", "neutral"],
            horizontal=True,
            key="ex_pol",
        )
    with c3:
        method = st.radio(
            "Method",
            ["Entity-level", "Document-level"],
            horizontal=True,
            key="ex_method",
        )

    if method == "Entity-level":
        _render_sentence_examples(sent_f, group, polarity)
    else:
        _render_document_examples(sent_f, doc_f, group, polarity)
