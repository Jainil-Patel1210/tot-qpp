# %% [markdown]
# # 04 — Retrieve rule variants and measure the dev oracle
# Attach two Kaggle Inputs: the private `jainilpatel12/tot-en-bm25-index`
# Dataset and the output of `tot-03-rule-variants`. Use CPU and Internet on.
# Save & Run All. Each variant writes a TREC run file; summary files go to
# `/kaggle/working`.

# %%
import json
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
index_files = list(INPUT.rglob('queries-dev-en.jsonl'))
variant_files = list(INPUT.rglob('variants-dev-en.jsonl'))
assert len(index_files) == len(variant_files) == 1, (index_files, variant_files)
INDEX = index_files[0].parent
VARIANTS = variant_files[0]
assert (INDEX / 'qrels-dev-en.txt').exists()
assert list(INDEX.glob('segments_*'))
print('Index:', INDEX)
print('Variants:', VARIANTS)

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
qrels = {}
with (INDEX / 'qrels-dev-en.txt').open() as f:
    for line in f:
        qid, _, docid, rel = line.split()
        if int(rel) > 0:
            qrels[qid] = docid
by_type = defaultdict(dict)
with VARIANTS.open(encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        qid, kind, text = row['qid'], row['variant'], row['text']
        assert qid in qrels and text and qid not in by_type[kind]
        by_type[kind][qid] = text
ORDER = ['original', 'clean', 'keywords', 'salient_sentences']
assert set(by_type) == set(ORDER) and len(qrels) == 500
assert all(set(by_type[kind]) == set(qrels) for kind in ORDER)
print('Dev queries:', len(qrels), 'variants:', sum(map(len, by_type.values())))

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

METRICS = ['DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000']
def aggregate(rows):
    return {key: sum(row[key] for row in rows) / len(rows) for key in METRICS}

searcher = LuceneSearcher(str(INDEX))
assert searcher.num_docs == 6_407_814, searcher.num_docs
searcher.set_bm25(0.9, 0.4)
per_type = {}
metrics = {}

for kind in ORDER:
    items = list(by_type[kind].items())
    rows = {}
    run_path = OUT / f'{kind}-dev.run'
    print('Starting', kind, flush=True)
    with run_path.open('w') as run:
        for start in range(0, len(items), 16):
            chunk = items[start:start + 16]
            try:
                hits = searcher.batch_search(
                    [text for _, text in chunk], [qid for qid, _ in chunk],
                    k=1000, threads=4,
                )
            except Exception as exc:
                print('Batch fallback:', kind, start, exc, flush=True)
                hits = {}
                for qid, text in chunk:
                    try:
                        hits[qid] = searcher.search(text, k=1000)
                    except Exception:
                        hits[qid] = searcher.search(' '.join(text.split()[:300]), k=1000)
            for qid, _ in chunk:
                docids = []
                for rank, hit in enumerate(hits.get(qid, []), 1):
                    docids.append(hit.docid)
                    run.write(f'{qid} Q0 {hit.docid} {rank} {hit.score:.4f} {kind}\n')
                relevant = qrels[qid]
                rank = docids.index(relevant) + 1 if relevant in docids else None
                rows[qid] = score_rank(rank)
            done = min(start + len(chunk), len(items))
            if done == 16 or done % 128 == 0 or done == len(items):
                print(kind, done, '/', len(items), flush=True)
    assert len(rows) == 500
    per_type[kind] = rows
    metrics[kind] = aggregate(list(rows.values()))
    print(kind, json.dumps({k: round(v, 4) for k, v in metrics[kind].items()}), flush=True)

# %%
oracle_rows = []
comparison_rows = []
for qid in qrels:
    # Ties favor the original because it is first in ORDER.
    chosen = max(ORDER, key=lambda kind: per_type[kind][qid]['DCG'])
    oracle_rows.append(per_type[chosen][qid])
    comparison_rows.append({
        'qid': qid, 'oracle_variant': chosen,
        'original_rank': per_type['original'][qid]['rank'],
        'oracle_rank': per_type[chosen][qid]['rank'],
        'variants': {kind: per_type[kind][qid] for kind in ORDER},
    })
metrics['oracle'] = aggregate(oracle_rows)
metrics['oracle_gap_dcg'] = metrics['oracle']['DCG'] - metrics['original']['DCG']
(OUT / 'rule-variant-dev-metrics.json').write_text(json.dumps(metrics, indent=2))
with (OUT / 'rule-variant-dev-perquery.jsonl').open('w') as f:
    for row in comparison_rows:
        f.write(json.dumps(row) + '\n')
print('Oracle:', json.dumps({k: round(v, 4) for k, v in metrics['oracle'].items()}))
print('DCG oracle gap:', round(metrics['oracle_gap_dcg'], 4))
print('Original DCG check (previous BM25: 0.0728):', round(metrics['original']['DCG'], 4))
print('Saved metrics, per-query comparison, and one .run file per variant')
