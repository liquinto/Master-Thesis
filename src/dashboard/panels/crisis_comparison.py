import pandas as pd
import plotly.express as px
import streamlit as st

from aggregation import aggregate, doc_by_group
from theme import UU_DIVERGING
from utils import pretty_crisis, pretty_group


def render(sent_f, doc_f, all_groups):
    st.subheader("Crisis Comparison")
    st.caption("How sentiment toward a single group shifts across crisis types.")

    col1, col2 = st.columns([2, 3])
    with col1:
        group = st.selectbox(
            "Social group",
            sorted(all_groups),
            format_func=pretty_group,
            key="cc_group",
        )
    with col2:
        method = st.radio(
            "Method",
            ["Entity-level", "Document-level", "Both"],
            horizontal=True,
            key="cc_method",
        )

    sent_g = sent_f[sent_f["group"] == group]
    if sent_g.empty:
        st.warning("No data for this group under the current filters.")
        return

    def _entity():
        a = aggregate(sent_g, ["topic"])
        a["method"] = "Entity-level"
        return a

    def _doc():
        br = doc_by_group(doc_f, sent_f)
        br = br[br["group"] == group]
        a = aggregate(br, ["topic"])
        a["method"] = "Document-level"
        return a

    if method == "Entity-level":
        agg = _entity()
    elif method == "Document-level":
        agg = _doc()
    else:
        agg = pd.concat([_entity(), _doc()], ignore_index=True)

    agg["topic_label"] = agg["topic"].map(pretty_crisis)
    agg = agg.sort_values("topic_label")

    if method == "Both":
        fig = px.bar(
            agg,
            x="topic_label",
            y="signed_mean",
            color="method",
            barmode="group",
            hover_data={"n": True, "signed_mean": ":.3f", "topic_label": False},
            labels={
                "signed_mean": "Mean signed sentiment",
                "topic_label": "Crisis",
                "method": "Method",
            },
        )
    else:
        fig = px.bar(
            agg,
            x="topic_label",
            y="signed_mean",
            color="signed_mean",
            color_continuous_scale=UU_DIVERGING,
            range_color=(-1, 1),
            hover_data={"n": True, "signed_mean": ":.3f", "topic_label": False},
            labels={"signed_mean": "Mean signed sentiment", "topic_label": "Crisis"},
        )
        fig.update_layout(coloraxis_showscale=False)

    fig.update_layout(yaxis_range=[-1, 1])
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Underlying numbers"):
        cols = (
            ["method", "topic_label", "signed_mean", "n"]
            if method == "Both"
            else ["topic_label", "signed_mean", "n"]
        )
        st.dataframe(
            agg[cols].rename(
                columns={
                    "method": "Method",
                    "topic_label": "Crisis",
                    "signed_mean": "Signed mean",
                    "n": "Units",
                }
            ),
            hide_index=True,
        )
