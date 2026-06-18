from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

MIN_DATE = pd.Timestamp("2005-01-01")
MAX_DATE = pd.Timestamp("2025-12-31")


@st.cache_data(show_spinner="Loading document-level sentiment…")
def load_doc() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "doc_sentiment.csv", parse_dates=["date"])
    df = df[(df["date"] >= MIN_DATE) & (df["date"] <= MAX_DATE)].copy()
    df["year"] = df["date"].dt.year
    return df


@st.cache_data(show_spinner="Loading article bodies…")
def load_article_bodies() -> pd.Series:
    """Return article bodies indexed positionally. `article_id` in the sentiment
    files equals the row index in `unified_crisis_news.csv`."""
    df = pd.read_csv(DATA_DIR / "unified_crisis_news.csv", usecols=["text"])
    return df["text"]


@st.cache_data(show_spinner="Loading sentence-level sentiment (≈1.5M rows, may take a minute)…")
def load_sentence() -> pd.DataFrame:
    df = pd.read_csv(
        DATA_DIR / "sentence_sentiment.csv",
        parse_dates=["date"],
        dtype={
            "topic": "category",
            "outlet": "category",
            "entity_type": "category",
            "group": "category",
            "layer": "category",
            "sentiment": "category",
        },
    )
    df = df[(df["date"] >= MIN_DATE) & (df["date"] <= MAX_DATE)].copy()
    df["year"] = df["date"].dt.year
    return df
