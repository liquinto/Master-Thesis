import pandas as pd
import plotly.express as px
import streamlit as st

from aggregation import aggregate, doc_by_group
from theme import UU_DIVERGING
from utils import pretty_group


def _entity_agg(sent_f):
    agg = aggregate(sent_f, ["group"])
    agg["method"] = "Entity-level"
    return agg


def _doc_agg(doc_f, sent_f):
    broadcast = doc_by_group(doc_f, sent_f)
    agg = aggregate(broadcast, ["group"])
    agg["method"] = "Document-level"
    return agg


def render(sent_f, doc_f):
    st.subheader("Sentiment by Social Group")
    st.caption(
        "Mean signed sentiment per group. Entity-level uses (sentence × group) "
        "mentions directly; document-level broadcasts each article's score to every "
        "group it mentions. Score = sign(label) × RePublic confidence, range −1 … +1."
    )

    method = st.radio(
        "Method",
        ["Entity-level", "Document-level", "Both"],
        horizontal=True,
        key="sbg_method",
    )

    if sent_f.empty:
        st.warning("No data matches the current filters.")
        return

    if method == "Entity-level":
        agg = _entity_agg(sent_f)
    elif method == "Document-level":
        agg = _doc_agg(doc_f, sent_f)
    else:
        agg = pd.concat([_entity_agg(sent_f), _doc_agg(doc_f, sent_f)], ignore_index=True)

    agg["group_label"] = agg["group"].map(pretty_group)

    if method == "Both":
        # Order y-axis by the entity-level signed_mean so both bars are comparable.
        order = (
            agg[agg["method"] == "Entity-level"]
            .sort_values("signed_mean")["group_label"]
            .tolist()
        )
        fig = px.bar(
            agg,
            x="signed_mean",
            y="group_label",
            color="method",
            orientation="h",
            barmode="group",
            category_orders={"group_label": order},
            hover_data={"n": True, "signed_mean": ":.3f", "group_label": False},
            labels={
                "signed_mean": "Mean signed sentiment",
                "group_label": "Social group",
                "method": "Method",
            },
        )
    else:
        agg = agg.sort_values("signed_mean")
        fig = px.bar(
            agg,
            x="signed_mean",
            y="group_label",
            orientation="h",
            color="signed_mean",
            color_continuous_scale=UU_DIVERGING,
            range_color=(-1, 1),
            hover_data={"n": True, "signed_mean": ":.3f", "group_label": False},
            labels={"signed_mean": "Mean signed sentiment", "group_label": "Social group"},
        )
        fig.update_layout(coloraxis_showscale=False)

    fig.update_layout(height=460, yaxis_title=None, xaxis_range=[-1, 1])
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Underlying numbers"):
        cols = ["method", "group_label", "signed_mean", "n"] if method == "Both" else ["group_label", "signed_mean", "n"]
        st.dataframe(
            agg[cols].rename(
                columns={
                    "method": "Method",
                    "group_label": "Group",
                    "signed_mean": "Signed mean",
                    "n": "Units",
                }
            ),
            hide_index=True,
        )
