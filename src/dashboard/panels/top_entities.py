import plotly.express as px
import streamlit as st

from theme import UU_DIVERGING
from utils import pretty_group

MIN_MENTIONS = 5


def render(sent_raw_f, all_groups):
    st.subheader("Top Entities per Group")
    st.caption(
        "Most-mentioned named entities within a group, with their entity-level "
        "mean signed sentiment. Uses raw (pre-dedup) mentions so each specific "
        "entity is counted. Entities with fewer than 5 mentions are excluded."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        group = st.selectbox(
            "Group",
            sorted(all_groups),
            format_func=pretty_group,
            key="te_group",
        )
    with c2:
        top_n = st.number_input("Top N", min_value=5, max_value=100, value=20, step=5, key="te_topn")
    with c3:
        sort_by = st.radio(
            "Sort by",
            ["Mentions", "Most negative", "Most positive"],
            horizontal=True,
            key="te_sort",
        )

    search = st.text_input(
        "Search entity (case-insensitive substring; leave empty to see top entities)",
        value="",
        key="te_search",
        placeholder="e.g. Rutte, Shell, vluchtelingen",
    )

    df = sent_raw_f[sent_raw_f["group"] == group]
    if df.empty:
        st.warning("No data for this group under the current filters.")
        return

    agg = df.groupby("entity_text", observed=True, as_index=False).agg(
        signed_mean=("signed", "mean"),
        n=("signed", "size"),
    )

    if search.strip():
        agg = agg[
            agg["entity_text"].str.contains(search.strip(), case=False, na=False, regex=False)
        ]
        if agg.empty:
            st.warning(f"No entities in {pretty_group(group)} match '{search}'.")
            return
    else:
        agg = agg[agg["n"] >= MIN_MENTIONS]
        if agg.empty:
            st.warning(f"No entities with at least {MIN_MENTIONS} mentions.")
            return

    if sort_by == "Mentions":
        agg = agg.sort_values("n", ascending=False).head(top_n)
    elif sort_by == "Most negative":
        agg = agg.sort_values("signed_mean").head(top_n)
    else:
        agg = agg.sort_values("signed_mean", ascending=False).head(top_n)

    fig = px.bar(
        agg.sort_values("signed_mean"),
        x="signed_mean",
        y="entity_text",
        orientation="h",
        color="signed_mean",
        color_continuous_scale=UU_DIVERGING,
        range_color=(-1, 1),
        hover_data={"n": True, "signed_mean": ":.3f"},
        labels={"signed_mean": "Mean signed sentiment", "entity_text": "Entity"},
    )
    fig.update_layout(
        height=max(320, 24 * len(agg)),
        coloraxis_showscale=False,
        yaxis_title=None,
        xaxis_range=[-1, 1],
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Underlying numbers"):
        st.dataframe(
            agg.rename(
                columns={"entity_text": "Entity", "signed_mean": "Signed mean", "n": "Mentions"}
            ),
            hide_index=True,
        )
