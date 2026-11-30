# %% [markdown]
# # 02 — BM25 and RM3 baselines on NTCIR-19 ToT English dev
# Attach the private `jainilpatel12/tot-en-bm25-index` dataset as an Input.
# CPU is sufficient. Enable Internet for the package install, then Save & Run All.
# Outputs are written to `/kaggle/working`.

# %%
import json
import math
import os
import subprocess
from pathlib import Path

INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working')
DEPTH = 1000

matches = list(INPUT.rglob('queries-dev-en.jsonl'))
assert len(matches) == 1, f'Expected one attached ToT index dataset; found {matches}'
INDEX = matches[0].parent
assert (INDEX / 'qrels-dev-en.txt').exists(), f'Missing dev qrels in {INDEX}'
assert list(INDEX.glob('segments_*')), f'Lucene index files missing from {INDEX}'
print('Index input:', INDEX)
print('Index files:', len(list(INDEX.iterdir())))

# %%
subprocess.run(['python', '-m', 'pip', 'install', '-q', 'pyserini', 'install-jdk'], check=True)
import jdk
java_home = jdk.install('21', path='/tmp/jdk')
os.environ['JAVA_HOME'] = java_home
os.environ['PATH'] = f"{java_home}/bin:" + os.environ['PATH']
subprocess.run(['java', '-version'], check=True)

# %%
import jnius_config
if not jnius_config.vm_running:
    jnius_config.add_options('-Xmx20g')
from pyserini.search.lucene import LuceneSearcher

queries = {}
with (INDEX / 'queries-dev-en.jsonl').open(encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        queries[str(row['query_id'])] = row['query']
qrels = {}
with (INDEX / 'qrels-dev-en.txt').open() as f:
    for line in f:
        qid, _, docid, rel = line.split()
        if int(rel) > 0:
            qrels[qid] = docid
assert len(queries) == len(qrels) == 500
print('Dev queries:', len(queries))

# %%
def search_all(searcher, queries, depth=DEPTH, batch_size=16):
    """Keep only docid and score to avoid retaining large Java hit objects."""
    items = list(queries.items())
    results = {}
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        try:
            hits = searcher.batch_search(
                [text for _, text in chunk], [qid for qid, _ in chunk],
                k=depth, threads=4,
            )
        except Exception as exc:
            print('Batch fallback:', start, exc, flush=True)
            hits = {}
            for qid, text in chunk:
                try:
                    hits[qid] = searcher.search(text, k=depth)
                except Exception:
                    hits[qid] = searcher.search(' '.join(text.split()[:300]), k=depth)
        for qid, _ in chunk:
            results[qid] = [(hit.docid, float(hit.score)) for hit in hits.get(qid, [])]
        if start == 0 or (start + len(chunk)) % 128 == 0:
            print(f'Searched {min(start + len(chunk), len(items))}/{len(items)}', flush=True)
    return results

def evaluate(results, qrels):
    per_query = []
    for qid, relevant in qrels.items():
        docids = [docid for docid, _ in results.get(qid, [])]
        rank = docids.index(relevant) + 1 if relevant in docids else None
        per_query.append({
            'qid': qid, 'rank': rank,
            'DCG': 1 / math.log2(rank + 1) if rank else 0.0,
            'RR': 1 / rank if rank else 0.0,
            'S@1': float(bool(rank and rank <= 1)),
            'S@10': float(bool(rank and rank <= 10)),
            'S@100': float(bool(rank and rank <= 100)),
            'S@1000': float(bool(rank and rank <= 1000)),
        })
    metrics = {key: sum(row[key] for row in per_query) / len(per_query)
               for key in ('DCG', 'RR', 'S@1', 'S@10', 'S@100', 'S@1000')}
    return metrics, per_query

def save(name, results, qrels):
    metrics, per_query = evaluate(results, qrels)
    (OUTPUT / f'{name}-dev-metrics.json').write_text(json.dumps(metrics, indent=2))
    with (OUTPUT / f'{name}-dev-perquery.jsonl').open('w') as f:
        for row in per_query:
            f.write(json.dumps(row) + '\n')
    with (OUTPUT / f'{name}-dev.run').open('w') as f:
        for qid, hits in results.items():
            for rank, (docid, score) in enumerate(hits, 1):
                f.write(f'{qid} Q0 {docid} {rank} {score:.4f} {name}\n')
    print(name, json.dumps({k: round(v, 4) for k, v in metrics.items()}), flush=True)
    return metrics

# %% [markdown]
# ## BM25: original query, k1=0.9, b=0.4

# %%
bm25 = LuceneSearcher(str(INDEX))
assert bm25.num_docs == 6_407_814, bm25.num_docs
bm25.set_bm25(0.9, 0.4)
bm25_results = search_all(bm25, queries)
bm25_metrics = save('bm25', bm25_results, qrels)
print('Expected earlier DCG ~0.0728; observed', round(bm25_metrics['DCG'], 4))
del bm25_results, bm25

# %% [markdown]
# ## BM25 + RM3: feedback terms=10, feedback docs=10, original weight=0.5

# %%
rm3 = LuceneSearcher(str(INDEX))
rm3.set_bm25(0.9, 0.4)
rm3.set_rm3(10, 10, 0.5)
rm3_results = search_all(rm3, queries)
rm3_metrics = save('rm3', rm3_results, qrels)
print('DCG difference (RM3 - BM25):', round(rm3_metrics['DCG'] - bm25_metrics['DCG'], 4))
print('Saved files:', sorted(p.name for p in OUTPUT.glob('*-dev*')))
