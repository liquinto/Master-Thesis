import pandas as pd
import plotly.express as px
import streamlit as st

from aggregation import aggregate, doc_by_group
from theme import UU_DIVERGING
from utils import pretty_group


def render(sent_f, doc_f, all_groups):
    st.subheader("Newspaper Comparison")
    st.caption("Sentiment toward a selected group, per outlet.")

    col1, col2 = st.columns([2, 3])
    with col1:
        group = st.selectbox(
            "Social group",
            sorted(all_groups),
            format_func=pretty_group,
            key="nc_group",
        )
    with col2:
        method = st.radio(
            "Method",
            ["Entity-level", "Document-level", "Both"],
            horizontal=True,
            key="nc_method",
        )

    sent_g = sent_f[sent_f["group"] == group]
    if sent_g.empty:
        st.warning("No data for this group under the current filters.")
        return

    def _entity():
        a = aggregate(sent_g, ["outlet"])
        a["method"] = "Entity-level"
        return a

    def _doc():
        br = doc_by_group(doc_f, sent_f)
        br = br[br["group"] == group]
        a = aggregate(br, ["outlet"])
        a["method"] = "Document-level"
        return a

    if method == "Entity-level":
        agg = _entity()
    elif method == "Document-level":
        agg = _doc()
    else:
        agg = pd.concat([_entity(), _doc()], ignore_index=True)

    if method == "Both":
        # Order x-axis by entity-level so bars are comparable
        order = (
            agg[agg["method"] == "Entity-level"]
            .sort_values("signed_mean")["outlet"]
            .tolist()
        )
        fig = px.bar(
            agg,
            x="outlet",
            y="signed_mean",
            color="method",
            barmode="group",
            category_orders={"outlet": order},
            hover_data={"n": True, "signed_mean": ":.3f"},
            labels={
                "signed_mean": "Mean signed sentiment",
                "outlet": "Outlet",
                "method": "Method",
            },
        )
    else:
        agg = agg.sort_values("signed_mean")
        fig = px.bar(
            agg,
            x="outlet",
            y="signed_mean",
            color="signed_mean",
            color_continuous_scale=UU_DIVERGING,
            range_color=(-1, 1),
            hover_data={"n": True, "signed_mean": ":.3f"},
            labels={"signed_mean": "Mean signed sentiment", "outlet": "Outlet"},
        )
        fig.update_layout(coloraxis_showscale=False)

    fig.update_layout(yaxis_range=[-1, 1])
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Underlying numbers"):
        cols = (
            ["method", "outlet", "signed_mean", "n"]
            if method == "Both"
            else ["outlet", "signed_mean", "n"]
        )
        st.dataframe(
            agg[cols].rename(
                columns={
                    "method": "Method",
                    "outlet": "Outlet",
                    "signed_mean": "Signed mean",
                    "n": "Units",
                }
            ),
            hide_index=True,
        )
