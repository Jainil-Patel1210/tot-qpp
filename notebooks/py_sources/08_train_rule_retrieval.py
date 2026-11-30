# %% [markdown]
# # 08 — Retrieve rule variants on train queries (batch 0)
# Attach the private BM25 index Dataset and the output of Notebook 03.
# Use Kaggle CPU with Internet on, then Save & Run All. Keep Notebook 05 in its
# GPU queue. This first run labels 500 train queries for a supervised selector.
# It writes compact per-variant labels and score features, not large TREC runs.
# To cover all 4,000 train queries later, change BATCH_ID to 1, ..., 7 and save
# a separate committed Kaggle version for each batch. Download each output.

# %%
import hashlib
import json
import math
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

BATCH_ID = 0
BATCH_SIZE = 500
ORDER = ['original', 'clean', 'keywords', 'salient_sentences']
assert 0 <= BATCH_ID < 8 and BATCH_SIZE == 500

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')

def one(name):
    matches = list(INPUT.rglob(name))
    assert len(matches) == 1, (name, matches)
    return matches[0]

INDEX = one('queries-train-en.jsonl').parent
VARIANTS = one('variants-train-en.jsonl')
QRELS = INDEX / 'qrels-train-en.txt'
assert QRELS.is_file() and list(INDEX.glob('segments_*'))
print('Index:', INDEX)
print('Variants:', VARIANTS)
print('Qrels:', QRELS)
print('Batch:', BATCH_ID, 'of 8; queries:', BATCH_SIZE, flush=True)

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
qrels = defaultdict(set)
with QRELS.open() as f:
    for line in f:
        qid, _, docid, rel = line.split()
        if int(rel) > 0:
            qrels[qid].add(docid)

variants = defaultdict(dict)
with VARIANTS.open(encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        qid, kind, query = row['qid'], row['variant'], row['text']
        assert kind in ORDER and query and kind not in variants[qid]
        variants[qid][kind] = query

assert len(variants) == 4000
assert all(set(kinds) == set(ORDER) for kinds in variants.values())
all_qids = sorted(variants, key=int)
selected_qids = all_qids[BATCH_ID * BATCH_SIZE:(BATCH_ID + 1) * BATCH_SIZE]
assert len(selected_qids) == BATCH_SIZE
assert all(qrels[qid] for qid in selected_qids), 'Missing positive train qrel'
print('Selected qids:', selected_qids[0], 'through', selected_qids[-1],
      'positive qrels:', sum(len(qrels[qid]) for qid in selected_qids), flush=True)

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
rows = []
fallbacks = []
for kind in ORDER:
    print('Starting', kind, flush=True)
    for start in range(0, BATCH_SIZE, 16):
        qids = selected_qids[start:start + 16]
        texts = [variants[qid][kind] for qid in qids]
        try:
            hits = searcher.batch_search(texts, qids, k=1000, threads=4)
        except Exception as exc:
            print('Batch fallback:', kind, start, str(exc)[:200], flush=True)
            fallbacks.append({'variant': kind, 'start': start, 'error': str(exc)[:300]})
            hits = {}
            for qid, query in zip(qids, texts):
                try:
                    hits[qid] = searcher.search(query, k=1000)
                except Exception as single_exc:
                    print('Query fallback:', kind, qid, str(single_exc)[:200], flush=True)
                    fallbacks.append({'variant': kind, 'qid': qid,
                                      'error': str(single_exc)[:300]})
                    hits[qid] = searcher.search(' '.join(query.split()[:300]), k=1000)
        assert set(hits) == set(qids), (kind, start, set(qids) - set(hits))
        for qid in qids:
            ranked = hits[qid]
            rank = next((i for i, hit in enumerate(ranked, 1)
                         if hit.docid in qrels[qid]), None)
            rows.append({'qid': qid, 'variant': kind, **score_rank(rank),
                         'score_features': score_features([h.score for h in ranked[:100]]),
                         'retrieved': len(ranked)})
        done = min(start + 16, BATCH_SIZE)
        if done == 16 or done % 128 == 0 or done == BATCH_SIZE:
            print(kind, done, '/', BATCH_SIZE, flush=True)
    print('Finished', kind, flush=True)

assert len(rows) == 4 * BATCH_SIZE
assert len({(row['qid'], row['variant']) for row in rows}) == len(rows)

# %%
by_qid = defaultdict(dict)
for row in rows:
    by_qid[row['qid']][row['variant']] = row
assert set(by_qid) == set(selected_qids)

name = f'train-rule-batch-{BATCH_ID:02d}'
with (OUT / f'{name}-pervariant.jsonl').open('w') as f:
    for row in rows:
        f.write(json.dumps(row) + '\n')

metrics = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
aggregates = {
    kind: {metric: sum(by_qid[qid][kind][metric] for qid in selected_qids) / BATCH_SIZE
           for metric in metrics}
    for kind in ORDER
}
aggregates['oracle'] = {
    metric: sum(by_qid[qid][max(ORDER, key=lambda kind: by_qid[qid][kind]['DCG'])][metric]
                for qid in selected_qids) / BATCH_SIZE
    for metric in metrics
}
manifest = {
    'batch_id': BATCH_ID,
    'batch_size': BATCH_SIZE,
    'total_train_queries': len(all_qids),
    'qid_order': 'numeric ascending',
    'qid_sha256': hashlib.sha256('\n'.join(selected_qids).encode()).hexdigest(),
    'first_qid': selected_qids[0],
    'last_qid': selected_qids[-1],
    'index_documents': searcher.num_docs,
    'bm25': {'k1': 0.9, 'b': 0.4, 'depth': 1000},
    'candidate_order': ORDER,
    'positive_qrels': sum(len(qrels[qid]) for qid in selected_qids),
    'fallbacks': fallbacks,
    'metrics': aggregates,
}
(OUT / f'{name}-manifest.json').write_text(json.dumps(manifest, indent=2))
print('Batch metrics:', json.dumps({kind: round(value['DCG'], 4)
                                     for kind, value in aggregates.items()}), flush=True)
print('Saved:', f'{name}-pervariant.jsonl', f'{name}-manifest.json', flush=True)
