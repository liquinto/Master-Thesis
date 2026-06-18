"""Sentiment aggregation helpers.

Aggregation strategy: map sentiment label to {positive: +1, neutral: 0, negative: -1},
multiply by sentiment_score (RePublic confidence), then average. This produces a single
score in [-1, +1] per slice.

Mention counting: for sentence-level data we collapse to one row per
(article, sentence, group), so co-occurring entities of the same group don't inflate
that group's count.
"""

from __future__ import annotations

import pandas as pd

SIGN_MAP = {"positive": 1, "neutral": 0, "negative": -1}


def with_signed(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `signed` column = sign(label) * sentiment_score."""
    out = df.copy()
    out["signed"] = out["sentiment"].map(SIGN_MAP).astype("float") * out["sentiment_score"]
    return out


def dedup_sentence_group(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (article_id, sentence, group). All entities in a sentence share the
    same sentiment in the upstream data, so this collapses duplicates without losing
    information."""
    return df.drop_duplicates(subset=["article_id", "sentence", "group"])


def aggregate(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean signed sentiment plus count, grouped by `by`."""
    g = df.groupby(by, observed=True, as_index=False).agg(
        signed_mean=("signed", "mean"),
        n=("signed", "size"),
    )
    return g


def doc_by_group(doc: pd.DataFrame, sent: pd.DataFrame) -> pd.DataFrame:
    """Broadcast each article's document-level signed sentiment to every group it
    mentions, returning one row per (article_id, group). Used so document-level
    sentiment can be aggregated by social group for comparison with entity-level."""
    article_groups = sent[["article_id", "topic", "outlet", "group"]].drop_duplicates()
    return article_groups.merge(
        doc[["article_id", "signed", "year"]], on="article_id", how="inner"
    )
