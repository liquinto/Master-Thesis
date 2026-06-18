import plotly.express as px
import streamlit as st

from aggregation import aggregate
from theme import UU_DIVERGING


LAYER_HINTS = {
    "entity_ruler": "phrase-list match (e.g. 'vluchtelingen' → migrants)",
    "known_person": "gazetteer of known named individuals",
    "role_context": "context-based role inference",
    "institution": "ORG mapped to an institutional category",
    "role_dep": "dependency-parser role detection",
    "role_matcher": "rule-based pattern match",
    "company_suffix": "ORG with company suffix (BV, NV, …)",
    "string": "fallback string match",
}


def render(sent_raw_f):
    st.subheader("Layer Breakdown")
    st.caption(
        "Mean signed sentiment per detection layer. Each entity mention is produced "
        "by one of several heuristics; this panel surfaces how each layer behaves. "
        "Uses raw (pre-dedup) mentions so the per-layer counts are accurate."
    )

    if sent_raw_f.empty:
        st.warning("No data matches the current filters.")
        return

    agg = aggregate(sent_raw_f, ["layer"]).sort_values("signed_mean")
    agg["hint"] = agg["layer"].map(LAYER_HINTS).fillna("")

    fig = px.bar(
        agg,
        x="signed_mean",
        y="layer",
        orientation="h",
        color="signed_mean",
        color_continuous_scale=UU_DIVERGING,
        range_color=(-1, 1),
        hover_data={"n": True, "signed_mean": ":.3f", "hint": True},
        labels={"signed_mean": "Mean signed sentiment", "layer": "Layer"},
    )
    fig.update_layout(
        height=380, coloraxis_showscale=False, yaxis_title=None, xaxis_range=[-1, 1]
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Underlying numbers"):
        st.dataframe(
            agg[["layer", "hint", "signed_mean", "n"]].rename(
                columns={
                    "layer": "Layer",
                    "hint": "Description",
                    "signed_mean": "Signed mean",
                    "n": "Mentions",
                }
            ),
            hide_index=True,
        )
