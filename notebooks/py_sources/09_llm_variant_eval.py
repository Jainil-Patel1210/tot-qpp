# %% [markdown]
# # 09 — Evaluate LLM query variants on dev
# Attach the private BM25 index Dataset and Notebook 05 output. Run on Kaggle
# CPU with Internet on, then Save & Run All. This compares the raw keyword
# rewrite, a deterministic normalized copy, and the description rewrite.
# Normalization uses no qrels; the raw Notebook 05 output is preserved.
# All retrieval settings match Notebook 04. No large TREC run files are saved.

# %%
import json
import math
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
ORDER = ['llm_keywords_raw', 'llm_keywords_normalized', 'llm_description']

def one(name):
    matches = list(INPUT.rglob(name))
    assert len(matches) == 1, (name, matches)
    return matches[0]

INDEX = one('queries-dev-en.jsonl').parent
SOURCE = one('variants-llm-dev-en.jsonl')
assert (INDEX / 'qrels-dev-en.txt').is_file()
assert list(INDEX.glob('segments_*'))
print('Index:', INDEX)
print('LLM variants:', SOURCE)

# %%
subprocess.run(['python', '-m', 'pip', 'install', '-q', 'pyserini', 'install-jdk'], check=True)
import jdk
java_home = jdk.install('21', path='/tmp/jdk')
os.environ['JAVA_HOME'] = java_home
os.environ['PATH'] = f"{java_home}/bin:" + os.environ['PATH']
import jnius_config
if not jnius_config.vm_running:
    jnius_config.add_options('-Xmx20g')
from pyserini.search.lucene import LuceneSearcher

# %%
def normalize_keywords(text):
    # Lexical tokens only: split joined terms and remove repeated words.
    # A 35-token cap enforces the original keyword prompt's maximum length.
    tokens = re.findall(r"[^\W_]+(?:'[^\W_]+)?", re.sub(r'[_\-–—]+', ' ', text),
                        flags=re.UNICODE)
    seen = set()
    output = []
    for token in tokens:
        key = token.casefold()
        if key not in seen:
            output.append(token)
            seen.add(key)
        if len(output) == 35:
            break
    return ' '.join(output)

qrels = {}
with (INDEX / 'qrels-dev-en.txt').open() as f:
    for line in f:
        qid, _, docid, rel = line.split()
        if int(rel) > 0:
            qrels.setdefault(qid, set()).add(docid)
assert len(qrels) == 500

variants = defaultdict(dict)
with SOURCE.open(encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        qid, kind, text = row['qid'], row['variant'], row['text']
        assert qid in qrels and text and kind in {'llm_keywords', 'llm_description'}
        name = 'llm_keywords_raw' if kind == 'llm_keywords' else 'llm_description'
        assert name not in variants[qid]
        variants[qid][name] = text
assert len(variants) == 500
for qid in variants:
    assert set(variants[qid]) == {'llm_keywords_raw', 'llm_description'}
    variants[qid]['llm_keywords_normalized'] = normalize_keywords(
        variants[qid]['llm_keywords_raw'])
    assert variants[qid]['llm_keywords_normalized']
assert all(set(kinds) == set(ORDER) for kinds in variants.values())
print('Queries:', len(variants), 'variants:', sum(map(len, variants.values())),
      'normalized changes:', sum(variants[q]['llm_keywords_raw'] !=
                                 variants[q]['llm_keywords_normalized'] for q in variants),
      flush=True)

with (OUT / 'variants-llm-dev-eval.jsonl').open('w', encoding='utf-8') as f:
    for qid, kinds in variants.items():
        for kind in ORDER:
            f.write(json.dumps({'qid': qid, 'variant': kind, 'text': kinds[kind]},
                               ensure_ascii=False) + '\n')

# %%
def score_rank(rank):
    return {
        'rank': rank,
        'DCG': 1 / math.log2(rank + 1) if rank else 0.0,
        'RR': 1 / rank if rank else 0.0,
        'S@1': float(bool(rank and rank <= 1)),
        'S@10': float(bool(rank and rank <= 10)),
        'S@100': float(bool(rank and rank <= 100)),
        'S@1000': float(bool(rank and rank <= 1000)),
    }

def score_features(scores):
    top = list(scores[:100])
    if not top:
        return {name: 0.0 for name in
                ('nqc_100', 'nqc_mean_100', 'top1', 'top10_mean', 'gap_1_10')}
    avg = mean(top)
    std = pstdev(top)
    top10 = top[:10]
    return {
        'nqc_100': std,
        'nqc_mean_100': std / max(abs(avg), 1e-9),
        'top1': top[0],
        'top10_mean': mean(top10),
        'gap_1_10': (top[0] - top10[-1]) / max(abs(top[0]), 1e-9),
    }

searcher = LuceneSearcher(str(INDEX))
assert searcher.num_docs == 6_407_814, searcher.num_docs
searcher.set_bm25(0.9, 0.4)
print('Index documents:', searcher.num_docs, flush=True)

# %%
qids = list(variants)
rows = []
fallbacks = []
for kind in ORDER:
    print('Starting', kind, flush=True)
    for start in range(0, len(qids), 16):
        chunk = qids[start:start + 16]
        texts = [variants[qid][kind] for qid in chunk]
        try:
            hits = searcher.batch_search(texts, chunk, k=1000, threads=4)
        except Exception as exc:
            print('Batch fallback:', kind, start, str(exc)[:200], flush=True)
            fallbacks.append({'variant': kind, 'start': start, 'error': str(exc)[:300]})
            hits = {}
            for qid, text in zip(chunk, texts):
                try:
                    hits[qid] = searcher.search(text, k=1000)
                except Exception as single_exc:
                    print('Query fallback:', kind, qid, str(single_exc)[:200], flush=True)
                    fallbacks.append({'variant': kind, 'qid': qid,
                                      'error': str(single_exc)[:300]})
                    hits[qid] = searcher.search(' '.join(text.split()[:300]), k=1000)
        assert set(hits) == set(chunk), (kind, start, set(chunk) - set(hits))
        for qid in chunk:
            ranked = hits[qid]
            rank = next((i for i, hit in enumerate(ranked, 1)
                         if hit.docid in qrels[qid]), None)
            rows.append({'qid': qid, 'variant': kind, **score_rank(rank),
                         'score_features': score_features([h.score for h in ranked[:100]]),
                         'retrieved': len(ranked)})
        done = min(start + 16, len(qids))
        if done == 16 or done % 128 == 0 or done == len(qids):
            print(kind, done, '/', len(qids), flush=True)
    print('Finished', kind, flush=True)

assert len(rows) == 1500
assert len({(row['qid'], row['variant']) for row in rows}) == 1500

# %%
with (OUT / 'llm-variant-dev-pervariant.jsonl').open('w') as f:
    for row in rows:
        f.write(json.dumps(row) + '\n')

by_qid = defaultdict(dict)
for row in rows:
    by_qid[row['qid']][row['variant']] = row
metrics = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
aggregates = {
    kind: {metric: sum(by_qid[qid][kind][metric] for qid in qids) / len(qids)
           for metric in metrics}
    for kind in ORDER
}
aggregates['llm_oracle'] = {
    metric: sum(by_qid[qid][max(ORDER, key=lambda kind: by_qid[qid][kind]['DCG'])][metric]
                for qid in qids) / len(qids)
    for metric in metrics
}
summary = {
    'queries': len(qids),
    'candidate_order': ORDER,
    'bm25': {'k1': 0.9, 'b': 0.4, 'depth': 1000},
    'index_documents': searcher.num_docs,
    'normalization': 'split underscores and dashes; deduplicate lexical tokens; cap at 35',
    'normalization_uses_qrels': False,
    'fallbacks': fallbacks,
    'metrics': aggregates,
}
(OUT / 'llm-variant-dev-metrics.json').write_text(json.dumps(summary, indent=2))
print('DCG:', json.dumps({kind: round(value['DCG'], 4)
                          for kind, value in aggregates.items()}), flush=True)
print('Saved evaluation variants, per-variant outcomes, and metrics', flush=True)
