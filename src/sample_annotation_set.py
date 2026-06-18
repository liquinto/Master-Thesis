"""Sample a stratified set of (entity, sentence) mentions for manual annotation.

Used to build a gold-standard set for evaluating:
  1. Sentiment classifier accuracy (sentence-level RePublic predictions vs human)
  2. Entity-to-group mapping accuracy (predicted group vs human judgement)

Stratification target: TARGET_PER_CELL samples per (topic, group, sentiment)
cell, taking what's available in sparse cells. Total caps at TOTAL_CAP.
Only entities with a non-'unclassified' predicted group are sampled, so every
row is anchored to a specific predicted social group.

Inputs (under data/):
  - sentence_sentiment.csv : one row per (entity, sentence) with the
      RePublic sentiment of the sentence containing the entity
  - doc_sentiment.csv      : one row per article with the article-level
      RePublic sentiment

Outputs (under data/):
  - annotation_sample.csv  : the annotation sheet (model predictions +
      empty columns for human labels)
  - annotation_coverage.csv: per-cell availability + sample counts,
      useful for spotting under-represented strata
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
SENTENCE_PATH = DATA_DIR / 'sentence_sentiment.csv'
DOC_PATH = DATA_DIR / 'doc_sentiment.csv'
OUTPUT_PATH = DATA_DIR / 'annotation_sample.csv'
COVERAGE_PATH = DATA_DIR / 'annotation_coverage.csv'

TARGET_PER_CELL = 4
TOTAL_CAP = 500
# Filter out fragments and very long sentences, both of which are unreliable to annotate.
MIN_WORDS = 6
MAX_WORDS = 60
# Avoid one chatty article dominating the sample within a cell.
MAX_PER_ARTICLE_PER_CELL = 1
RANDOM_SEED = 42

SENTIMENT_CLASSES = ['negative', 'neutral', 'positive']


def main() -> None:
    print(f'Loading {SENTENCE_PATH.name}...')
    sent = pd.read_csv(SENTENCE_PATH)
    print(f'  {len(sent):,} rows, columns: {list(sent.columns)}')

    print(f'Loading {DOC_PATH.name}...')
    doc = pd.read_csv(DOC_PATH)[['article_id', 'sentiment', 'sentiment_score']]
    doc = doc.rename(columns={
        'sentiment': 'doc_sentiment',
        'sentiment_score': 'doc_sentiment_score',
    })

    # Sentence-level sentiment IS the entity-level signal per the chosen
    # definition (sentiment of the sentence containing the entity).
    sent = sent.rename(columns={
        'sentiment': 'entity_sentiment',
        'sentiment_score': 'entity_sentiment_score',
    })

    before = len(sent)
    sent = sent[sent['group'].notna() & (sent['group'] != 'unclassified')]
    sent = sent[sent['entity_sentiment'].isin(SENTIMENT_CLASSES)]
    sent = sent.dropna(subset=['sentence', 'entity_text'])
    word_count = sent['sentence'].str.split().str.len()
    sent = sent[word_count.between(MIN_WORDS, MAX_WORDS)]
    print(
        f'After filtering (unclassified / NaN / sentiment label / '
        f'word_count {MIN_WORDS}-{MAX_WORDS}): {len(sent):,} / {before:,} rows'
    )

    sent = sent.drop_duplicates(
        subset=['article_id', 'sentence', 'entity_text', 'group']
    )
    print(f'After dedup: {len(sent):,} rows')

    sent = sent.merge(doc, on='article_id', how='left')

    topics = sorted(sent['topic'].dropna().unique())
    groups = sorted(sent['group'].dropna().unique())
    print(f'\nStrata: {len(topics)} topics × {len(groups)} groups × '
          f'{len(SENTIMENT_CLASSES)} sentiments = '
          f'{len(topics) * len(groups) * len(SENTIMENT_CLASSES)} cells')

    sampled_parts = []
    coverage_rows = []

    for topic in topics:
        for group in groups:
            for sentiment in SENTIMENT_CLASSES:
                cell = sent[
                    (sent['topic'] == topic)
                    & (sent['group'] == group)
                    & (sent['entity_sentiment'] == sentiment)
                ]
                n_available = len(cell)

                # One row per article first, then sample TARGET_PER_CELL.
                # Random shuffle, then keep first row per article, then take head.
                if n_available > 0:
                    shuffled = cell.sample(frac=1, random_state=RANDOM_SEED)
                    diversified = (
                        shuffled.groupby('article_id', sort=False)
                        .head(MAX_PER_ARTICLE_PER_CELL)
                    )
                    take = diversified.head(TARGET_PER_CELL)
                    sampled_parts.append(take)
                    n_taken = len(take)
                else:
                    n_taken = 0

                coverage_rows.append({
                    'topic': topic,
                    'group': group,
                    'sentiment': sentiment,
                    'available': n_available,
                    'sampled': n_taken,
                })

    sample = pd.concat(sampled_parts, ignore_index=True)
    sample = sample.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    if len(sample) > TOTAL_CAP:
        print(f'Trimming {len(sample)} → {TOTAL_CAP} rows (hard cap)')
        sample = sample.iloc[:TOTAL_CAP].copy()

    sample.insert(0, 'sample_id', range(1, len(sample) + 1))

    # Manual-annotation columns. Instruct annotator:
    #   true_sentiment   : positive | neutral | negative (always fill in)
    #   true_group       : leave blank if predicted `group` is correct,
    #                      else write the correct group label
    #   notes            : free-form
    sample['true_sentiment'] = ''
    sample['true_group'] = ''
    sample['notes'] = ''

    sample = sample[[
        'sample_id',
        'article_id', 'topic', 'outlet', 'date',
        'sentence',
        'entity_text', 'entity_type',
        'group', 'layer',
        'doc_sentiment', 'doc_sentiment_score',
        'entity_sentiment', 'entity_sentiment_score',
        'true_sentiment', 'true_group', 'notes',
    ]]

    sample.to_csv(OUTPUT_PATH, index=False)
    print(f'\nSaved {len(sample)} annotation rows → {OUTPUT_PATH}')

    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(COVERAGE_PATH, index=False)
    print(f'Saved coverage table → {COVERAGE_PATH}')

    print('\n=== Sampled rows by (topic, sentiment) ===')
    print(
        coverage.pivot_table(
            index='topic', columns='sentiment',
            values='sampled', aggfunc='sum',
        ).to_string()
    )

    print('\n=== Sampled rows by (group, sentiment) ===')
    print(
        coverage.pivot_table(
            index='group', columns='sentiment',
            values='sampled', aggfunc='sum',
        ).to_string()
    )

    empty = coverage[coverage['available'] == 0]
    sparse = coverage[(coverage['available'] > 0) & (coverage['available'] < TARGET_PER_CELL)]
    print(
        f'\nCells with 0 candidates: {len(empty)} / {len(coverage)}'
        f'   |   cells with <{TARGET_PER_CELL} candidates: {len(sparse)}'
    )


if __name__ == '__main__':
    main()
