"""
Generate report figures from unified_crisis_features.csv and sentence_sentiment.csv.
Outputs saved to ../LaTeX/figures/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_theme(style='whitegrid', palette='tab10')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'serif'

DATA_PATH = '../data/unified_crisis_features.csv'
SENT_PATH = '../data/sentence_sentiment.csv'
ANN_PATH  = '../data/annotation_sample.csv'
OUT_DIR   = '../LaTeX/figures/'

CRISIS_ORDER  = ['ai', 'climate', 'corona', 'migration']
CRISIS_LABELS = {'ai': 'AI', 'climate': 'Climate', 'corona': 'COVID-19', 'migration': 'Migration'}
PALETTE       = dict(zip(CRISIS_ORDER, sns.color_palette('tab10', 4)))

# Sentiment colour scheme used consistently across all sentiment figures
NEG_COLOR = '#d62728'
NEU_COLOR = '#aec7e8'
POS_COLOR = '#2ca02c'
SENT_COLORS  = [NEG_COLOR, NEU_COLOR, POS_COLOR]
SENT_CLASSES = ['negative', 'neutral', 'positive']
SENT_DISPLAY = ['Negative', 'Neutral', 'Positive']

GROUP_LABELS = {
    'judicial':           'Judicial',
    'politicians':        'Politicians',
    'activists':          'Activists',
    'citizens':           'Citizens',
    'labor':              'Labor',
    'migrants':           'Migrants',
    'international_orgs': 'Intl. orgs',
    'media':              'Media',
    'healthcare':         'Healthcare',
    'companies':          'Companies',
    'experts':            'Experts',
}

CORE_OUTLETS  = ['AD', 'Telegraaf', 'Volkskrant', 'Trouw']
OUTLET_DISPLAY = {
    'AD':        'AD',
    'Telegraaf': 'De Telegraaf',
    'Volkskrant':'de Volkskrant',
    'Trouw':     'Trouw',
}

df = pd.read_csv(DATA_PATH, parse_dates=['date'])
print(f'Loaded {len(df):,} rows from unified_crisis_features')

# Figure 1: Temporal distribution (articles per year by crisis type)
df_years = df[(df['date'] >= '2005-01-01') & (df['date'] <= '2025-12-31')].copy()
df_years['year'] = df_years['date'].dt.year

fig, ax = plt.subplots(figsize=(9, 4))
for topic in CRISIS_ORDER:
    subset = df_years[df_years['topic'] == topic].groupby('year').size()
    ax.plot(subset.index, subset.values,
            label=CRISIS_LABELS[topic], color=PALETTE[topic], linewidth=2)

ax.axvline(2015, color='grey', linestyle='--', linewidth=1, alpha=0.7)
ax.axvline(2020, color='grey', linestyle=':', linewidth=1, alpha=0.7)
ax.axvline(2022, color='grey', linestyle='-.', linewidth=1, alpha=0.7)
ax.text(2015.15, ax.get_ylim()[1] * 0.97, '2015', fontsize=7.5, color='grey', va='top')
ax.text(2020.15, ax.get_ylim()[1] * 0.97, '2020', fontsize=7.5, color='grey', va='top')
ax.text(2022.15, ax.get_ylim()[1] * 0.97, '2022', fontsize=7.5, color='grey', va='top')

ax.set_xlabel('Year')
ax.set_ylabel('Article count')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.legend(frameon=True, fontsize=9)
ax.set_xlim(2007, 2026)
fig.tight_layout()
fig.savefig(OUT_DIR + 'temporal_distribution.pdf', bbox_inches='tight')
fig.savefig(OUT_DIR + 'temporal_distribution.png', bbox_inches='tight')
print('Saved temporal_distribution')

# Figure 2: Word count distribution by crisis type (boxplot)
fig, ax = plt.subplots(figsize=(7, 4))
data = [df.loc[df['topic'] == t, 'word_count'].dropna() for t in CRISIS_ORDER]
bp = ax.boxplot(data,
                labels=[CRISIS_LABELS[t] for t in CRISIS_ORDER],
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color='black', linewidth=1.5))
for patch, topic in zip(bp['boxes'], CRISIS_ORDER):
    patch.set_facecolor(PALETTE[topic])
    patch.set_alpha(0.75)

ax.axhline(50, color='red', linestyle='--', linewidth=1, alpha=0.8, label='50-word threshold')
ax.set_ylabel('Word count')
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR + 'wordcount_distribution.pdf', bbox_inches='tight')
fig.savefig(OUT_DIR + 'wordcount_distribution.png', bbox_inches='tight')
print('Saved wordcount_distribution')

# Load sentence-level sentiment data (shared by Figures 3 to 7)
print('Loading sentence_sentiment.csv ...')
sent = pd.read_csv(SENT_PATH,
    usecols=['topic', 'outlet', 'date', 'group', 'sentiment'])
sent = sent[sent['group'] != 'unclassified'].copy()
sent['date']   = pd.to_datetime(sent['date'], errors='coerce')
sent['year']   = sent['date'].dt.year
sent['is_neg'] = (sent['sentiment'] == 'negative').astype(int)
print(f'Loaded {len(sent):,} classified mentions')

# Group order derived from data: most to least negative, used across all figures
group_neg  = sent.groupby('group')['is_neg'].mean().sort_values(ascending=False)
GROUP_ORDER = [g for g in group_neg.index if g in GROUP_LABELS]

# Figure 3: Group sentiment, stacked horizontal bar chart
shares = (sent.groupby(['group', 'sentiment'])
              .size()
              .unstack(fill_value=0)
              .apply(lambda r: r / r.sum(), axis=1)
              [SENT_CLASSES])

# Reverse GROUP_ORDER so barh puts judicial at the top
plot_order = [g for g in reversed(GROUP_ORDER) if g in shares.index]
shares_plot = shares.loc[plot_order]
y_labels    = [GROUP_LABELS[g] for g in plot_order]
corpus_neg  = sent['is_neg'].mean() * 100

fig, ax = plt.subplots(figsize=(8, 5))
left = np.zeros(len(shares_plot))
for col, color, label in zip(SENT_CLASSES, SENT_COLORS, SENT_DISPLAY):
    ax.barh(y_labels, shares_plot[col] * 100, left=left, color=color, label=label)
    left += shares_plot[col].values * 100

ax.axvline(corpus_neg, color='black', linestyle='--', linewidth=1,
           label=f'Corpus baseline ({corpus_neg:.1f}%)')
ax.set_xlabel('Share of mentions (%)')
ax.set_xlim(0, 100)
ax.legend(loc='lower right', fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR + 'group_sentiment_stacked.pdf', bbox_inches='tight')
fig.savefig(OUT_DIR + 'group_sentiment_stacked.png', bbox_inches='tight')
print('Saved group_sentiment_stacked')

# Figure 4: Group × crisis type heatmap (% negative)
piv_topic = (sent[sent['topic'].isin(CRISIS_ORDER)]
             .pivot_table(index='group', columns='topic',
                          values='is_neg', aggfunc='mean') * 100)
piv_topic = piv_topic.loc[GROUP_ORDER, CRISIS_ORDER]
piv_topic.index   = [GROUP_LABELS[g] for g in piv_topic.index]
piv_topic.columns = [CRISIS_LABELS[t] for t in piv_topic.columns]

fig, ax = plt.subplots(figsize=(6, 5.5))
sns.heatmap(piv_topic, annot=True, fmt='.1f', cmap='YlOrRd',
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': '% negative mentions'},
            vmin=25, vmax=65, ax=ax)
ax.set_xlabel('')
ax.set_ylabel('')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
fig.tight_layout()
fig.savefig(OUT_DIR + 'group_topic_heatmap.pdf', bbox_inches='tight')
fig.savefig(OUT_DIR + 'group_topic_heatmap.png', bbox_inches='tight')
print('Saved group_topic_heatmap')

# Figure 5: Group × outlet heatmap (% negative, core four outlets)
piv_outlet = (sent[sent['outlet'].isin(CORE_OUTLETS)]
              .pivot_table(index='group', columns='outlet',
                           values='is_neg', aggfunc='mean') * 100)
piv_outlet = piv_outlet.loc[GROUP_ORDER, CORE_OUTLETS]
piv_outlet.index   = [GROUP_LABELS[g] for g in piv_outlet.index]
piv_outlet.columns = [OUTLET_DISPLAY[o] for o in piv_outlet.columns]

fig, ax = plt.subplots(figsize=(6, 5.5))
sns.heatmap(piv_outlet, annot=True, fmt='.1f', cmap='YlOrRd',
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': '% negative mentions'},
            vmin=25, vmax=65, ax=ax)
ax.set_xlabel('')
ax.set_ylabel('')
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right')
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
fig.tight_layout()
fig.savefig(OUT_DIR + 'group_outlet_heatmap.pdf', bbox_inches='tight')
fig.savefig(OUT_DIR + 'group_outlet_heatmap.png', bbox_inches='tight')
print('Saved group_outlet_heatmap')

# Figure 6: Confidence calibration, accuracy by confidence quintile
ann = pd.read_csv(ANN_PATH)
ann['entity_correct'] = (ann['entity_sentiment'] == ann['true_sentiment']).astype(int)
ann['doc_correct']    = (ann['doc_sentiment']    == ann['true_sentiment']).astype(int)

entity_cal = (ann.assign(qbin=pd.qcut(ann['entity_sentiment_score'], q=5, duplicates='drop'))
                 .groupby('qbin', observed=True)
                 .agg(accuracy=('entity_correct', 'mean'))
                 .reset_index())
doc_cal = (ann.assign(qbin=pd.qcut(ann['doc_sentiment_score'], q=5, duplicates='drop'))
              .groupby('qbin', observed=True)
              .agg(accuracy=('doc_correct', 'mean'))
              .reset_index())

x = np.arange(1, 6)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x[:len(entity_cal)], entity_cal['accuracy'] * 100,
        'o-', color='steelblue', linewidth=2, label='Entity level')
ax.plot(x[:len(doc_cal)], doc_cal['accuracy'] * 100,
        's--', color='darkorange', linewidth=2, label='Document level')
ax.set_xlabel('Confidence quintile (Q1 = lowest, Q5 = highest)')
ax.set_ylabel('Accuracy (%)')
ax.set_xticks(x)
ax.set_xticklabels([f'Q{i}' for i in x])
ax.set_ylim(0, 100)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR + 'confidence_calibration.pdf', bbox_inches='tight')
fig.savefig(OUT_DIR + 'confidence_calibration.png', bbox_inches='tight')
print('Saved confidence_calibration')

# Figure 7: Temporal trends, % negative by group, 2008 to 2025
# Six groups chosen to show both directions: trending less negative and more negative
TREND_GROUPS = ['migrants', 'citizens', 'international_orgs', 'experts',
                'judicial', 'activists']
TREND_COLORS = {
    'migrants':           '#1f77b4',
    'citizens':           '#ff7f0e',
    'international_orgs': '#9467bd',
    'experts':            '#17becf',
    'judicial':           '#d62728',
    'activists':          '#e377c2',
}
TREND_DISPLAY = {
    'migrants':           'Migrants',
    'citizens':           'Citizens',
    'international_orgs': 'Intl. orgs',
    'experts':            'Experts',
    'judicial':           'Judicial',
    'activists':          'Activists',
}

sent_t  = sent[sent['year'].between(2008, 2025) & sent['group'].isin(TREND_GROUPS)].copy()
yearly  = (sent_t.groupby(['year', 'group'])['is_neg']
                 .mean()
                 .reset_index()
                 .rename(columns={'is_neg': 'pct_neg'}))
yearly['pct_neg'] *= 100

fig, ax = plt.subplots(figsize=(9, 5))
for grp in TREND_GROUPS:
    sub = yearly[yearly['group'] == grp].sort_values('year')
    ax.plot(sub['year'], sub['pct_neg'],
            color=TREND_COLORS[grp], linewidth=1.5, label=TREND_DISPLAY[grp])

ax.axvline(2015, color='grey', linestyle='--', linewidth=1, alpha=0.6)
ax.axvline(2020, color='grey', linestyle=':', linewidth=1, alpha=0.6)
ax.axvline(2022, color='grey', linestyle='-.', linewidth=1, alpha=0.6)
ax.text(2015.15, ax.get_ylim()[1] * 0.99, '2015', fontsize=7.5, color='grey', va='top')
ax.text(2020.15, ax.get_ylim()[1] * 0.99, '2020', fontsize=7.5, color='grey', va='top')
ax.text(2022.15, ax.get_ylim()[1] * 0.99, '2022', fontsize=7.5, color='grey', va='top')

ax.set_xlabel('Year')
ax.set_ylabel('% negative mentions')
ax.set_xlim(2008, 2025)
ax.legend(fontsize=9, loc='upper right')
fig.tight_layout()
fig.savefig(OUT_DIR + 'temporal_trends_groups.pdf', bbox_inches='tight')
fig.savefig(OUT_DIR + 'temporal_trends_groups.png', bbox_inches='tight')
print('Saved temporal_trends_groups')

print('Done.')
