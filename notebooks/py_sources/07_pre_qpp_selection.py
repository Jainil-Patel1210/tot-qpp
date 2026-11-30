# %% [markdown]
# # 07 — Pre-retrieval QPP selection for rule variants
# Attach three Inputs: the private BM25 index Dataset, output from Notebook 03
# (rule variants), and output from Notebook 04 (per-query oracle labels).
# Run on Kaggle CPU with Internet on. No retrieval run is needed: term statistics
# come from the existing Lucene index. These are explicitly defined lexical
# predictors inspired by the SIGIR 2026 QPP variant-selection paper.

# %%
import json
import math
import os
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
def one(name):
    matches = list(INPUT.rglob(name))
    assert len(matches) == 1, (name, matches)
    return matches[0]

INDEX = one('queries-dev-en.jsonl').parent
VARIANTS = one('variants-dev-en.jsonl')
LABELS = one('rule-variant-dev-perquery.jsonl')
assert list(INDEX.glob('segments_*'))
print('Index:', INDEX)
print('Variants:', VARIANTS)
print('Oracle comparison:', LABELS)

# %%
subprocess.run(['python', '-m', 'pip', 'install', '-q', 'pyserini', 'install-jdk'], check=True)
import jdk
java_home = jdk.install('21', path='/tmp/jdk')
os.environ['JAVA_HOME'] = java_home
os.environ['PATH'] = f"{java_home}/bin:" + os.environ['PATH']
import jnius_config
if not jnius_config.vm_running:
    jnius_config.add_options('-Xmx20g')
from pyserini.index.lucene import LuceneIndexReader
reader = LuceneIndexReader(str(INDEX))
stats = reader.stats()
N = stats['documents']
T = stats['total_terms']
assert N == 6_407_814 and T > 0, stats
print('Index stats:', stats)

# %%
@lru_cache(maxsize=100_000)
def term_counts(term):
    # `reader.analyze` already produced a Lucene term; skip reanalysis.
    return reader.get_term_counts(term, analyzer=None)

def features(text):
    tokens = reader.analyze(text)
    counts = Counter(tokens)
    indexed = [(term, frequency, *term_counts(term))
               for term, frequency in counts.items()]
    indexed = [(term, frequency, df, cf) for term, frequency, df, cf in indexed
               if df > 0 and cf > 0]
    if not indexed:
        return {name: 0.0 for name in
                ('idf_avg', 'idf_max', 'idf_sum', 'ictf_avg', 'scq_avg', 'scs_full')}
    idfs = [math.log((N + 1) / (df + 1)) for _, _, df, _ in indexed]
    ictfs = [math.log((T + 1) / (cf + 1)) for _, _, _, cf in indexed]
    scqs = [(1 + math.log(cf)) * idf for (_, _, _, cf), idf in zip(indexed, idfs)]
    qlength = sum(frequency for _, frequency, _, _ in indexed)
    scs = sum((frequency / qlength) * math.log((frequency / qlength) / (cf / T))
              for _, frequency, _, cf in indexed)
    return {
        'idf_avg': sum(idfs) / len(idfs),
        'idf_max': max(idfs),
        'idf_sum': sum(idfs),
        'ictf_avg': sum(ictfs) / len(ictfs),
        'scq_avg': sum(scqs) / len(scqs),
        'scs_full': scs,
    }

# %%
ORDER = ['original', 'clean', 'keywords', 'salient_sentences']
variants = defaultdict(dict)
with VARIANTS.open(encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        variants[row['qid']][row['variant']] = row['text']
labels = {row['qid']: row for row in map(json.loads, LABELS.open())}
assert len(variants) == len(labels) == 500
assert all(set(kinds) == set(ORDER) for kinds in variants.values())

feature_rows = []
for i, (qid, kinds) in enumerate(variants.items(), 1):
    for kind in ORDER:
        feature_rows.append({'qid': qid, 'variant': kind,
                             'features': features(kinds[kind])})
    if i == 1 or i % 100 == 0:
        print('Computed features for', i, '/500 queries', flush=True)
with (OUT / 'pre-qpp-dev-features.jsonl').open('w') as f:
    for row in feature_rows:
        f.write(json.dumps(row) + '\n')
print('Term-stat cache:', term_counts.cache_info())

# %%
lookup = {(r['qid'], r['variant']): r['features'] for r in feature_rows}
methods = list(feature_rows[0]['features'])
metric_names = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
original = sum(row['variants']['original']['DCG'] for row in labels.values()) / 500
oracle = sum(row['variants'][row['oracle_variant']]['DCG'] for row in labels.values()) / 500
fixed_keywords = sum(row['variants']['keywords']['DCG'] for row in labels.values()) / 500
results = {}
with (OUT / 'pre-qpp-dev-selections.jsonl').open('w') as output:
    for method in methods:
        chosen = {qid: max(ORDER, key=lambda kind: lookup[(qid, kind)][method])
                  for qid in labels}
        scores = {metric: sum(labels[qid]['variants'][kind][metric]
                              for qid, kind in chosen.items()) / 500
                  for metric in metric_names}
        results[method] = {**scores,
                           'gap_closed_vs_original': (scores['DCG'] - original) / (oracle - original),
                           'chosen_types': dict(Counter(chosen.values()))}
        for qid, kind in chosen.items():
            output.write(json.dumps({'qid': qid, 'method': method, 'variant': kind,
                                     'prediction': lookup[(qid, kind)][method],
                                     'DCG': labels[qid]['variants'][kind]['DCG']}) + '\n')
summary = {'index_documents': N, 'index_total_terms': T, 'candidates': ORDER,
           'tie_order': ORDER, 'original_DCG': original,
           'fixed_keywords_DCG': fixed_keywords, 'oracle_DCG': oracle,
           'methods': results}
(OUT / 'pre-qpp-dev-metrics.json').write_text(json.dumps(summary, indent=2))
print(json.dumps({name: round(result['DCG'], 4) for name, result in results.items()}, indent=2))
print('Fixed keywords:', round(fixed_keywords, 4), 'oracle:', round(oracle, 4))
