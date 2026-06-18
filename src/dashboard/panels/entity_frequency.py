import plotly.express as px
import streamlit as st

from utils import pretty_group


def render(sent_f):
    st.subheader("Entity Frequency")
    st.caption(
        "How often each social group is referenced. 'Mentions' counts one row per "
        "(sentence × group); 'Articles' counts distinct articles in which the group appears."
    )

    metric = st.radio(
        "Count",
        ["Mentions (sentence × group)", "Articles mentioning group"],
        horizontal=True,
        key="ef_metric",
    )

    if sent_f.empty:
        st.warning("No data matches the current filters.")
        return

    if metric.startswith("Mentions"):
        counts = sent_f.groupby("group", observed=True).size().reset_index(name="count")
    else:
        counts = (
            sent_f.groupby("group", observed=True)["article_id"]
            .nunique()
            .reset_index(name="count")
        )

    counts["group_label"] = counts["group"].map(pretty_group)
    counts = counts.sort_values("count")

    fig = px.bar(
        counts,
        x="count",
        y="group_label",
        orientation="h",
        text="count",
        labels={"count": metric, "group_label": "Social group"},
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(height=420, yaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Underlying numbers"):
        st.dataframe(
            counts[["group_label", "count"]].rename(
                columns={"group_label": "Group", "count": metric}
            ),
            hide_index=True,
        )
