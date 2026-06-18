import pandas as pd
import plotly.express as px
import streamlit as st

from aggregation import aggregate
from utils import pretty_crisis


def render(doc_f, sent_f):
    st.subheader("Method Comparison")
    st.caption(
        "Document-level vs entity-level (sentence × group) signed sentiment, "
        "restricted to articles that have both."
    )

    overlap_ids = set(doc_f["article_id"]) & set(sent_f["article_id"])
    if not overlap_ids:
        st.warning("No overlapping articles under the current filters.")
        return

    doc_overlap = doc_f[doc_f["article_id"].isin(overlap_ids)]
    sent_overlap = sent_f[sent_f["article_id"].isin(overlap_ids)]

    doc_agg = aggregate(doc_overlap, ["topic"])
    doc_agg["method"] = "Document-level"
    sent_agg = aggregate(sent_overlap, ["topic"])
    sent_agg["method"] = "Entity-level (sentence × group)"

    combined = pd.concat([doc_agg, sent_agg], ignore_index=True)
    combined["topic_label"] = combined["topic"].map(pretty_crisis)

    fig = px.bar(
        combined,
        x="topic_label",
        y="signed_mean",
        color="method",
        barmode="group",
        hover_data={"n": True, "signed_mean": ":.3f", "topic_label": False},
        labels={"signed_mean": "Mean signed sentiment", "topic_label": "Crisis", "method": "Method"},
    )
    fig.update_layout(yaxis_range=[-1, 1])
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Underlying numbers"):
        st.dataframe(
            combined[["method", "topic_label", "signed_mean", "n"]].rename(
                columns={
                    "method": "Method",
                    "topic_label": "Crisis",
                    "signed_mean": "Signed mean",
                    "n": "Units",
                }
            ),
            hide_index=True,
        )
