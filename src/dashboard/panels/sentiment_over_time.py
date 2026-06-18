import plotly.express as px
import streamlit as st

from aggregation import aggregate, doc_by_group
from utils import pretty_group


def render(sent_f, doc_f, all_groups):
    st.subheader("Sentiment Over Time")
    st.caption(
        "Yearly mean signed sentiment for selected groups. Years with fewer than "
        "the minimum sample threshold are hidden to reduce noise."
    )

    c1, c2, c3 = st.columns([3, 2, 2])
    with c1:
        default = [g for g in ["migrants", "politicians"] if g in all_groups]
        groups = st.multiselect(
            "Groups",
            sorted(all_groups),
            default=default or all_groups[:2],
            format_func=pretty_group,
            key="sot_groups",
        )
    with c2:
        method = st.radio(
            "Method",
            ["Entity-level", "Document-level"],
            horizontal=True,
            key="sot_method",
        )
    with c3:
        min_n = st.number_input(
            "Min sample per year", min_value=1, max_value=10000, value=30, step=10, key="sot_minn"
        )

    if not groups:
        st.info("Pick at least one group.")
        return

    if method == "Entity-level":
        df = sent_f[sent_f["group"].isin(groups)]
    else:
        df = doc_by_group(doc_f, sent_f[sent_f["group"].isin(groups)])

    if df.empty:
        st.warning("No data for the selected groups.")
        return

    agg = aggregate(df, ["year", "group"])
    agg = agg[agg["n"] >= min_n]
    if agg.empty:
        st.warning("No years meet the minimum sample threshold. Lower it to see results.")
        return
    agg["group_label"] = agg["group"].map(pretty_group)

    fig = px.line(
        agg.sort_values("year"),
        x="year",
        y="signed_mean",
        color="group_label",
        markers=True,
        hover_data={"n": True, "signed_mean": ":.3f"},
        labels={
            "signed_mean": "Mean signed sentiment",
            "year": "Year",
            "group_label": "Group",
        },
    )
    fig.update_layout(yaxis_range=[-1, 1])
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Underlying numbers"):
        st.dataframe(
            agg[["group_label", "year", "signed_mean", "n"]].rename(
                columns={
                    "group_label": "Group",
                    "year": "Year",
                    "signed_mean": "Signed mean",
                    "n": "Units",
                }
            ),
            hide_index=True,
        )
